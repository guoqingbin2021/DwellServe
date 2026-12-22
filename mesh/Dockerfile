FROM python:3.12-slim
WORKDIR /apps
COPY . .
USER 65534:65534
ENTRYPOINT ["python","-Bu","network.py"]
