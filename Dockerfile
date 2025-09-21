FROM python:3.11-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e .
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
CMD ["bash"]
