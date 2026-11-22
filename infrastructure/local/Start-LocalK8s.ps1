param(
    [string]$EnvFile = ".env"
)

$ErrorActionPreference = "Stop"

Write-Host "=> Checking Docker Desktop Kubernetes context..." -ForegroundColor Cyan
kubectl config use-context docker-desktop | Out-Null

if (-not (Test-Path $EnvFile)) {
    throw "Missing eduvia-ai env file: $EnvFile (copy .env.example to .env first)"
}

Write-Host "=> Building Eduvia AI Docker image (eduvia/ai:latest)..." -ForegroundColor Cyan
docker build -t eduvia/ai:latest .
if ($LASTEXITCODE -ne 0) {
    throw "Docker build failed for eduvia/ai:latest."
}

Write-Host "=> Creating/updating eduvia-ai-secrets..." -ForegroundColor Cyan
kubectl create secret generic eduvia-ai-secrets --from-env-file=$EnvFile --dry-run=client -o yaml | kubectl apply -f -

Write-Host "=> Applying Eduvia AI Kubernetes manifests..." -ForegroundColor Cyan
kubectl apply -k infrastructure\k8s
kubectl rollout restart deployment/eduvia-ai

Write-Host "=> Waiting for deployment/eduvia-ai to become ready..." -ForegroundColor Cyan
kubectl rollout status deployment/eduvia-ai --timeout=180s

Write-Host "=> Eduvia AI pod is running! Internal cluster URL: http://eduvia-ai:8000" -ForegroundColor Green
