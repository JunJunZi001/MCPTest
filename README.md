# MCPTest

A simple Python MCP demo project.

## Files

- `server.py`: MCP server with `add` and `multiply` tools.
- `agent.py`: simple agent that uses Qwen to decide whether to call MCP tools.
- `requirements.txt`: Python dependencies.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Start the simple agent:

```powershell
python .\agent.py
```

Run the MCP server directly:

```powershell
python .\server.py
```
