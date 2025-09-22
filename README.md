# iisc-b12-cds9

## Setup & Installation

1. **Clone the repository**
	```bash
	git clone <repo-url>
	cd iisc-b12-cds9
	```

2. **Create and activate a Python virtual environment (recommended)**
	```bash
	python3 -m venv venv
	source venv/bin/activate
	```

3. **Install dependencies**
	```bash
	pip install --upgrade pip
	pip install -r requirements.txt
	```

4. **Set your HuggingFace API token**
	- Edit `create_react_agent.py` and set your `HF_TOKEN` variable, or export it as an environment variable:
	```bash
	export HUGGINGFACEHUB_API_TOKEN=your_token_here
	```

5. **Run the FastAPI application**
	```bash
	uvicorn create_react_agent:app --port 8001
	```

6. **Access the API**
	- The API will be available at: http://localhost:8001
	- Interactive docs: http://localhost:8001/docs

## Notes
- Make sure you are using Python 3.10 or higher.
- If you encounter issues with package versions, recreate your virtual environment and reinstall dependencies.
- For development, you may want to install additional tools (e.g., `black`, `flake8`).

---
For any issues, please contact the maintainer or open an issue in the repository.