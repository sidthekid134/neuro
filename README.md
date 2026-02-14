# Neuro System

A local AI system with homeostatic regulation and memory consolidation.

## Setup

1. Install dependencies:
   ```bash
   pipenv install
   # If you want to run the UI, you also need:
   pipenv install fastapi uvicorn
   ```

## Running the System

### CLI Mode
To interact with the system in the terminal:
```bash
python src/main.py
```

### UI Mode
To run the web interface (Chat + Status Dashboard):
```bash
python run_ui.py
```
Then open [http://localhost:8000](http://localhost:8000) in your browser.

## Features
- **Neural Interface**: MLX-based local LLM inference.
- **Hippocampal Memory**: Long-term episodic memory using ChromaDB.
- **Homeostasis**: Simulated sleep pressure and regulation.
- **Web UI**: Real-time status monitoring and chat interface.
