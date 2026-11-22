param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "pods", "logs", "events")]
    [string]$Command = "pods"
)

switch ($Command) {
    "start"  { & "$PSScriptRoot\infrastructure\local\Start-LocalK8s.ps1" }
    "stop"   { kubectl delete -k "$PSScriptRoot\infrastructure\k8s" }
    "pods"   { kubectl get pods -l app=eduvia-ai }
    "logs"   { kubectl logs -l app=eduvia-ai --tail=100 -f }
    "events" { kubectl get events --sort-by=.lastTimestamp }
}
