BACKEND_DIR ?= ../eduvia-backend
TF_DIR ?= $(BACKEND_DIR)/infrastructure/terraform
AWS_OPS = powershell -NoProfile -ExecutionPolicy Bypass -File $(BACKEND_DIR)/infrastructure/scripts/aws-ops.ps1 -TfDir $(TF_DIR)
SECRETS_SYNC = powershell -NoProfile -ExecutionPolicy Bypass -File $(BACKEND_DIR)/infrastructure/scripts/sync-secrets.ps1 -Prefix /eduvia/eduvia-ai -Region eu-north-1
COMPOSE_FILE = infrastructure/docker/docker-compose.yml
SSH_OPTIONS = -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o StrictHostKeyChecking=no
DEPLOY_ENV_FILE ?= .env.production
DEPLOY_BRANCH ?= dev
AI_GIT_URL ?= https://github.com/OlamidotunIY/eduvia-ai.git

ifeq ($(OS),Windows_NT)
    SSH = C:\Windows\sysnative\OpenSSH\ssh.exe
    SCP = C:\Windows\sysnative\OpenSSH\scp.exe
    RUN_MAKE = cmd /c "$(MAKE)"
    SSH_KEY ?= $(if $(wildcard $(USERPROFILE)\.ssh\id_rsa_aws),$(USERPROFILE)\.ssh\id_rsa_aws,$(USERPROFILE)\.ssh\id_rsa_azure)
    VM_IP = $(shell $(AWS_OPS) ip)
else
    SSH = ssh
    SCP = scp
    RUN_MAKE = $(MAKE)
    SSH_KEY ?= $(if $(wildcard ~/.ssh/id_rsa_aws),~/.ssh/id_rsa_aws,~/.ssh/id_rsa_azure)
    INSTANCE_ID = $(shell terraform -chdir=$(TF_DIR) output -raw instance_id)
    AWS_REGION = $(shell terraform -chdir=$(TF_DIR) output -raw aws_region)
    VM_IP = $(shell aws ec2 describe-instances --instance-ids $(INSTANCE_ID) --region $(AWS_REGION) --query "Reservations[0].Instances[0].PublicIpAddress" --output text)
endif

.PHONY: up down drop restart ps local-logs local-prune \
        deploy-stack build-image prune-runtime-images logs \
        push-secrets pull-secrets list-secrets

# ── Local Docker Workflow ─────────────────────────────────────────────────────
up:
	docker compose -f $(COMPOSE_FILE) up -d --build

down:
	docker compose -f $(COMPOSE_FILE) down

drop:
	docker compose -f $(COMPOSE_FILE) down -v --remove-orphans

restart:
	docker compose -f $(COMPOSE_FILE) down
	docker compose -f $(COMPOSE_FILE) up -d --build

ps:
	docker compose -f $(COMPOSE_FILE) ps

local-logs:
	docker compose -f $(COMPOSE_FILE) logs -f --tail=200

local-prune:
	docker builder prune -f
	docker image prune -f

# ── Remote AWS K3s Deployment ─────────────────────────────────────────────────
deploy-stack:
	$(if $(wildcard $(DEPLOY_ENV_FILE)),,$(error Missing deployment environment file: $(DEPLOY_ENV_FILE)))
	@echo "=> Syncing $(DEPLOY_ENV_FILE) to AWS K3s EC2 ($(VM_IP))..."
	@$(SCP) -O $(SSH_OPTIONS) -i $(SSH_KEY) $(DEPLOY_ENV_FILE) ubuntu@$(VM_IP):/tmp/.env.ai.production
	$(RUN_MAKE) build-image
	@echo "=> Applying eduvia-ai-secrets and Kubernetes manifests..."
	$(SSH) $(SSH_OPTIONS) -i $(SSH_KEY) ubuntu@$(VM_IP) "export KUBECONFIG=/home/ubuntu/.kube/config && trap 'rm -f /tmp/.env.ai.production' EXIT && sed -i 's/\r$$//' /tmp/.env.ai.production && kubectl create secret generic eduvia-ai-secrets --from-env-file=/tmp/.env.ai.production --dry-run=client -o yaml | kubectl apply -f - && AI_IMAGE=$$(cat /tmp/eduvia-ai-image) && kubectl apply -k eduvia-ai/infrastructure/k8s && kubectl set image deployment/eduvia-ai eduvia-ai=$$AI_IMAGE && kubectl rollout status deployment/eduvia-ai --timeout=180s"
	$(RUN_MAKE) prune-runtime-images
	@echo "=> Eduvia AI deployed successfully!"

build-image:
	@echo "=> Building commit-tagged Eduvia AI image and importing into K3s..."
	$(SSH) $(SSH_OPTIONS) -i $(SSH_KEY) ubuntu@$(VM_IP) "if [ ! -d 'eduvia-ai' ]; then git clone $(AI_GIT_URL) eduvia-ai; fi && cd eduvia-ai && git fetch origin $(DEPLOY_BRANCH) && git checkout $(DEPLOY_BRANCH) && git pull --ff-only origin $(DEPLOY_BRANCH) && AI_IMAGE=eduvia/ai:$$(git rev-parse --short HEAD) && sudo docker build -t $$AI_IMAGE . && sudo docker save $$AI_IMAGE | sudo k3s ctr images import - && echo $$AI_IMAGE | sudo tee /tmp/eduvia-ai-image >/dev/null && echo \"Built $$AI_IMAGE\""

prune-runtime-images:
	@echo "=> Pruning unused Docker build cache and K3s images..."
	$(SSH) $(SSH_OPTIONS) -i $(SSH_KEY) ubuntu@$(VM_IP) "sudo docker builder prune -af && sudo docker image prune -af && sudo k3s crictl rmi --prune"

logs:
	$(SSH) $(SSH_OPTIONS) -t -i $(SSH_KEY) ubuntu@$(VM_IP) "export KUBECONFIG=/home/ubuntu/.kube/config && kubectl logs -l app=eduvia-ai --tail=200 --follow"

push-secrets:
	$(SECRETS_SYNC) push

pull-secrets:
	$(SECRETS_SYNC) pull

list-secrets:
	$(SECRETS_SYNC) list
