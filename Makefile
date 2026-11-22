TF_DIR ?= ../eduvia-backend/infrastructure/terraform
VM_IP = $(shell terraform -chdir=$(TF_DIR) output -raw k3s_vm_public_ip)
SSH_OPTIONS = -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=2 -o StrictHostKeyChecking=no
DEPLOY_ENV_FILE ?= .env.production
DEPLOY_BRANCH ?= dev
AI_GIT_URL ?= https://github.com/OlamidotunIY/eduvia-ai.git

ifeq ($(OS),Windows_NT)
    SSH = C:\Windows\sysnative\OpenSSH\ssh.exe
    SCP = C:\Windows\sysnative\OpenSSH\scp.exe
    SSH_KEY = $(USERPROFILE)\.ssh\id_rsa_azure
else
    SSH = ssh
    SCP = scp
    SSH_KEY = ~/.ssh/id_rsa_azure
endif

.PHONY: deploy-stack build-image logs kb-start kb-stop kb-pods kb-logs

deploy-stack:
	$(if $(wildcard $(DEPLOY_ENV_FILE)),,$(error Missing deployment environment file: $(DEPLOY_ENV_FILE)))
	@echo "=> Syncing $(DEPLOY_ENV_FILE) to Azure K3s VM..."
	@$(SCP) -O $(SSH_OPTIONS) -i $(SSH_KEY) $(DEPLOY_ENV_FILE) ubuntu@$(VM_IP):/tmp/.env.ai.production
	$(MAKE) build-image
	@echo "=> Applying eduvia-ai-secrets and Kubernetes manifests..."
	$(SSH) $(SSH_OPTIONS) -i $(SSH_KEY) ubuntu@$(VM_IP) "export KUBECONFIG=/home/ubuntu/.kube/config && trap 'rm -f /tmp/.env.ai.production' EXIT && kubectl create secret generic eduvia-ai-secrets --from-env-file=/tmp/.env.ai.production --dry-run=client -o yaml | kubectl apply -f - && AI_IMAGE=$$(cat /tmp/eduvia-ai-image) && kubectl apply -k eduvia-ai/infrastructure/k8s && kubectl set image deployment/eduvia-ai eduvia-ai=$$AI_IMAGE && kubectl rollout status deployment/eduvia-ai --timeout=180s"
	@echo "=> Eduvia AI deployed successfully!"

build-image:
	@echo "=> Building commit-tagged Eduvia AI image and loading into K3s..."
	$(SSH) $(SSH_OPTIONS) -i $(SSH_KEY) ubuntu@$(VM_IP) "if [ ! -d 'eduvia-ai' ]; then git clone $(AI_GIT_URL) eduvia-ai; fi && cd eduvia-ai && git fetch origin $(DEPLOY_BRANCH) && git checkout $(DEPLOY_BRANCH) && git pull --ff-only origin $(DEPLOY_BRANCH) && AI_IMAGE=eduvia/ai:$$(git rev-parse --short HEAD) && sudo docker build -t $$AI_IMAGE . && sudo docker save $$AI_IMAGE | sudo k3s ctr images import - && echo $$AI_IMAGE | sudo tee /tmp/eduvia-ai-image >/dev/null && echo \"Built $$AI_IMAGE\""

logs:
	$(SSH) $(SSH_OPTIONS) -t -i $(SSH_KEY) ubuntu@$(VM_IP) "export KUBECONFIG=/home/ubuntu/.kube/config && kubectl logs -l app=eduvia-ai --tail=200 --follow"

kb-start:
	powershell -ExecutionPolicy Bypass -File infrastructure/local/Start-LocalK8s.ps1

kb-stop:
	kubectl delete -k infrastructure/k8s

kb-pods:
	kubectl get pods -l app=eduvia-ai

kb-logs:
	kubectl logs -l app=eduvia-ai --tail=100 -f
