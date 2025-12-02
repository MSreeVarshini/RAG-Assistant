# Docker Setup Guide for RAG Assistant

## Quick Start

### Option 1: Using Docker Compose (Recommended)

```bash
# Stop and remove the running container
docker stop rag_assistant
docker rm rag_assistant

# Build and run with docker-compose
docker-compose up -d

# Check logs
docker-compose logs -f

# Stop the service
docker-compose down
```

### Option 2: Using Docker CLI

```bash
# Build the image
docker build -t rag_assistant:latest .

# Run the container
docker run -d \
  --name rag_assistant \
  -p 8000:8000 \
  -v $(pwd)/app/vectorstore:/app/vectorstore \
  -v $(pwd)/.env:/app/.env:ro \
  rag_assistant:latest

# View logs
docker logs -f rag_assistant

# Stop the container
docker stop rag_assistant

# Remove the container
docker rm rag_assistant
```

## Current Status

✅ **Docker image built and running**
- Image: `rag_assistant:latest`
- Container ID: `8c31ad0a5f52`
- Status: **UP and running**
- Port: `8000:8000`
- API Response: **200 OK**

## URL Access

Once running, access the RAG Assistant at:

```
http://localhost:8000
```

## Docker Architecture

```
┌──────────────────────────────────────────┐
│         Docker Container                 │
├──────────────────────────────────────────┤
│                                          │
│  ┌────────────────────────────────────┐  │
│  │ Python 3.10 Slim Base Image        │  │
│  └────────────────────────────────────┘  │
│                  │                       │
│                  ▼                       │
│  ┌────────────────────────────────────┐  │
│  │ FastAPI Application                │  │
│  │ ├─ /           (GET)  - Web UI     │  │
│  │ ├─ /ask        (POST) - Query API  │  │
│  │ └─ /reset      (GET)  - Clear Chat│  │
│  └────────────────────────────────────┘  │
│                  │                       │
│                  ▼                       │
│  ┌────────────────────────────────────┐  │
│  │ LangGraph RAG Agent                │  │
│  │ ├─ LLM: Groq ChatGroq              │  │
│  │ ├─ Tools: retrieve_documents       │  │
│  │ └─ State: Message History          │  │
│  └────────────────────────────────────┘  │
│                  │                       │
│                  ▼                       │
│  ┌────────────────────────────────────┐  │
│  │ FAISS Vector Database (Mounted)    │  │
│  │ - Location: /app/vectorstore       │  │
│  │ - Embeddings: 384-dimensional      │  │
│  │ - k-neighbors: 3                   │  │
│  └────────────────────────────────────┘  │
│                                          │
└──────────────────────────────────────────┘
         │              │
         │              │
         ▼              ▼
    Port 8000    Volume Mount
    (External)   (Persistent)
```

## Volume Mounts

### 1. Vectorstore Volume
- **Host Path**: `./app/vectorstore`
- **Container Path**: `/app/vectorstore`
- **Purpose**: Persist FAISS index across container restarts
- **Permissions**: Read-Write

### 2. Environment Variables Volume
- **Host Path**: `./.env`
- **Container Path**: `/app/.env`
- **Purpose**: Provide API keys (GROQ_API_KEY)
- **Permissions**: Read-Only (ro)

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The container will read this at startup.

## Dockerfile Structure

```dockerfile
FROM python:3.10-slim
├── WORKDIR /app
├── COPY requirements.txt
├── RUN pip install
├── COPY app/
└── CMD uvicorn main:app --host 0.0.0.0 --port 8000
```

### Key Points:
- **Base Image**: `python:3.10-slim` (lightweight, ~150MB)
- **Layer Cache**: requirements.txt copied first for efficient rebuilding
- **Working Directory**: `/app` (standard convention)
- **Entry Point**: Uvicorn with host `0.0.0.0` (accessible from outside container)
- **Port**: `8000` (mapped to host port in compose/run command)

## Useful Docker Commands

### View Container Status
```bash
docker ps                          # Running containers
docker ps -a                       # All containers
docker inspect rag_assistant       # Detailed container info
```

### View Logs
```bash
docker logs rag_assistant          # Show all logs
docker logs -f rag_assistant       # Follow logs (tail -f)
docker logs --tail 50 rag_assistant # Last 50 lines
```

### Resource Usage
```bash
docker stats rag_assistant         # CPU, memory, network usage
```

### Execute Commands in Container
```bash
docker exec -it rag_assistant bash          # Interactive shell
docker exec rag_assistant python --version  # Run single command
```

### Clean Up
```bash
docker stop rag_assistant          # Stop container
docker rm rag_assistant            # Remove container
docker rmi rag_assistant:latest    # Remove image
docker system prune                # Remove all unused resources
```

## Health Check

The docker-compose includes a health check:

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 40s
```

Check health status:
```bash
docker ps                          # STATUS column shows (healthy) or (unhealthy)
docker inspect rag_assistant | grep -A 5 "Health"
```

## Troubleshooting

### Container won't start
```bash
# Check logs for errors
docker logs rag_assistant

# Verify image exists
docker images | grep rag_assistant

# Rebuild image
docker build -t rag_assistant:latest .
```

### Port already in use
```bash
# Option 1: Use different port
docker run -p 8001:8000 rag_assistant:latest

# Option 2: Kill process using port 8000
# On Windows: netstat -ano | findstr 8000
```

### Volume mount issues
```bash
# Verify volume mount
docker inspect rag_assistant | grep -A 10 Mounts

# Check if vectorstore exists
ls -la app/vectorstore

# Check if .env exists
ls -la .env
```

### API not responding
```bash
# Test endpoint from inside container
docker exec rag_assistant curl http://localhost:8000

# Test from host
curl http://localhost:8000
Invoke-WebRequest http://localhost:8000  # PowerShell
```

## Performance Tips

1. **Use volume mounts** instead of copying data into image
2. **Pin dependencies** in requirements.txt for reproducibility
3. **Use health checks** to monitor container status
4. **Set resource limits** to prevent runaway processes
5. **Use multi-stage builds** if image size is concern (future optimization)

## Production Deployment

For production, consider:

```yaml
# Enhanced docker-compose.yml for production
services:
  rag_assistant:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: rag_assistant_prod
    ports:
      - "8000:8000"
    volumes:
      - ./app/vectorstore:/app/vectorstore
      - ./.env.prod:/app/.env:ro
    environment:
      PYTHONUNBUFFERED: 1
      LOG_LEVEL: info
    restart: always
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 2G
        reservations:
          cpus: '1'
          memory: 1G
    # Add logging
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
```

## Version Info

- **Base Image**: python:3.10-slim
- **FastAPI**: Latest from requirements.txt
- **LangChain**: >= 0.1.0
- **LangGraph**: >= 0.1.0
- **FAISS**: CPU version (use faiss-gpu for GPU support)

## Next Steps

1. ✅ Docker image built and running
2. ✅ Container accessible at http://localhost:8000
3. ✅ Volumes mounted for persistence
4. ⏭ (Optional) Push to Docker Hub for sharing
5. ⏭ (Optional) Deploy to cloud (AWS, Azure, GCP)

## Useful Resources

- [Docker Documentation](https://docs.docker.com/)
- [Docker Compose Reference](https://docs.docker.com/compose/compose-file/)
- [FastAPI Deployment](https://fastapi.tiangolo.com/deployment/docker/)
- [LangChain Deployment](https://python.langchain.com/docs/deployment/)

---

**Status**: ✅ RAG Assistant is running in Docker and ready to use!
