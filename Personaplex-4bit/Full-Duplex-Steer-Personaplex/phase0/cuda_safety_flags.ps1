# Source this before generation/extraction runs
$env:TORCHDYNAMO_DISABLE='1'
$env:NO_TORCH_COMPILE='1'
$env:NO_CUDA_GRAPH='1'
Write-Host 'CUDA safety flags set for PersonaPlex runs.'
