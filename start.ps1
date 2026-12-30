$env:HF_HUB_OFFLINE = "1"
Set-Location $PSScriptRoot
& "C:\Users\mutah\ai-env\Scripts\uvicorn.exe" app.api.main:app --reload --host 127.0.0.1 --port 8000
