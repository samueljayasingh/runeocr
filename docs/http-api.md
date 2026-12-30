# HTTP API

```bash
uv run uvicorn runeocr.api:app --port 8001
curl -F file=@report.pdf "http://localhost:8001/ocr?format=markdown"
```

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `POST /ocr` | Upload a `file` and get its content back |
| `GET /docs` | Swagger UI |

## `POST /ocr` options

| Query parameter | Values | Default |
|---|---|---|
| `format` | `json`, `text`, `markdown`, `html` | `json` |
| `model` | `fast`, `accurate` | `fast` |
| `tables` | `true`, `false` | `true` |

| Status | Meaning |
|---|---|
| `413` | The file is too large or has too many pages |
| `415` | The file is not a readable PDF or image |
| `422` | A parameter is missing or invalid |

![Calling the service with curl](media/api.gif)

!!! warning
    The service has no authentication or rate limiting. Put it behind a gateway before exposing it.
