# DatasetHub Docker Deployment Guide

## Prerequisites

- Docker Engine 20.10+
- Docker Compose 2.0+
- At least 4GB of available RAM
- 10GB of available disk space

## Quick Start

### 1. Setup Environment Variables

```bash
# Copy the example environment file
cp .env.docker.example .env

# Edit .env with your configuration
nano .env
```

Required environment variables:
- `VAULT_TOKEN` - Your Vault authentication token
- `SSO_CLIENT_ID` - Authentik OAuth client ID
- `SSO_CLIENT_SECRET` - Authentik OAuth client secret

### 2. Build and Run

```bash
# Build and start all services
make dev

# Or using docker-compose directly
docker-compose build
docker-compose up -d
```

### 3. Access the Application

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Documentation: http://localhost:8000/docs

## Available Commands

### Using Make

```bash
make help          # Show all available commands
make build         # Build Docker images
make up            # Start services in detached mode
make down          # Stop and remove containers
make logs          # Show logs from all services
make restart       # Restart all services
make clean         # Remove containers and images
```

### Using Docker Compose

```bash
# Build images
docker-compose build

# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild and restart
docker-compose down
docker-compose build --no-cache
docker-compose up -d
```

## Production Deployment

### 1. Build Production Images

```bash
# Build optimized production images
docker-compose -f docker-compose.prod.yml build
```

### 2. Configure Production Environment

Update `.env` with production values:
```env
BACKEND_URL=https://api.yourdomain.com
FRONTEND_URL=https://yourdomain.com
NEXT_PUBLIC_API_BASE_URL=https://api.yourdomain.com
S3_DEBUG=false
```

### 3. Deploy with Docker Compose

```bash
# Start production services
docker-compose -f docker-compose.prod.yml up -d

# Or using Make
make prod
```

### 4. Setup SSL/TLS (Optional)

1. Place SSL certificates in `./ssl/` directory
2. Uncomment SSL configuration in `nginx.conf`
3. Update domain names in nginx configuration
4. Restart nginx service

## Container Architecture

```
┌─────────────────────────────────────────┐
│           Nginx (Port 80/443)           │
│         (Reverse Proxy - Optional)       │
└────────────┬────────────┬────────────────┘
             │            │
    ┌────────▼────┐  ┌────▼──────┐
    │   Frontend  │  │  Backend   │
    │  (Port 3000)│  │ (Port 8000)│
    │   Next.js   │  │  FastAPI   │
    └─────────────┘  └──────┬─────┘
                            │
                    ┌───────▼────────┐
                    │  External APIs  │
                    │  - Vault        │
                    │  - LakeFS       │
                    │  - Authentik    │
                    └────────────────┘
```

## Health Checks

Check service health:
```bash
# Check all services
make health

# Check backend
curl http://localhost:8000/health

# Check frontend
curl http://localhost:3000
```

## Troubleshooting

### Backend Issues

```bash
# View backend logs
docker-compose logs backend

# Access backend shell
docker-compose exec backend /bin/bash

# Check backend health
curl http://localhost:8000/health
```

### Frontend Issues

```bash
# View frontend logs
docker-compose logs frontend

# Access frontend shell
docker-compose exec frontend /bin/sh

# Rebuild frontend
docker-compose build --no-cache frontend
docker-compose up -d frontend
```

### Database Issues

```bash
# Access SQLite database
docker-compose exec backend sqlite3 /app/app.db

# Reset database
docker-compose exec backend rm /app/app.db
docker-compose restart backend
```

### Network Issues

```bash
# Inspect network
docker network inspect dataset_visualizer_datasethub-network

# Recreate network
docker-compose down
docker network prune
docker-compose up -d
```

## Performance Tuning

### Backend Optimization

Edit `docker-compose.prod.yml`:
```yaml
backend:
  deploy:
    resources:
      limits:
        cpus: '4'
        memory: 4G
```

### Frontend Optimization

Edit `docker-compose.prod.yml`:
```yaml
frontend:
  deploy:
    resources:
      limits:
        cpus: '2'
        memory: 2G
```

## Backup and Restore

### Backup

```bash
# Backup database
docker-compose exec backend cp /app/app.db /app/data/app.db.backup

# Backup volumes
docker run --rm -v datasethub_backend-data:/data -v $(pwd):/backup alpine tar czf /backup/backup.tar.gz /data
```

### Restore

```bash
# Restore database
docker-compose exec backend cp /app/data/app.db.backup /app/app.db

# Restore volumes
docker run --rm -v datasethub_backend-data:/data -v $(pwd):/backup alpine tar xzf /backup/backup.tar.gz -C /
```

## Security Considerations

1. **Environment Variables**: Never commit `.env` files with sensitive data
2. **Network Isolation**: Use internal networks for service communication
3. **SSL/TLS**: Always use HTTPS in production
4. **Updates**: Regularly update base images and dependencies
5. **Secrets Management**: Consider using Docker Secrets or external secret management

## Monitoring

For production deployments, consider adding:
- Prometheus for metrics collection
- Grafana for visualization
- ELK stack for log aggregation
- Health check endpoints monitoring

## Support

For issues or questions:
1. Check the logs: `docker-compose logs`
2. Verify environment variables in `.env`
3. Ensure all required services are running
4. Check network connectivity between containers
