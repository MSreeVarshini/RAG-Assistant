FROM python:3.10-slim

# Use a unix-style working directory inside the Linux-based image
WORKDIR /app

# Copy and install dependencies first (leverages Docker layer cache)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY app /app

# Start the FastAPI app with Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
