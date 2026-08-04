# Auto_prd_test_expert 运行前置条件检查

检查日期：2026-08-04  
本次操作范围：仅克隆仓库、静态阅读源码/配置、检查本机环境；未安装依赖、未构建镜像、未启动应用。

## 项目入口

项目是一个 Python 3.10 + Streamlit + Gemini API + ChromaDB 的本地 Web 应用。

主要入口：

```bash
streamlit run ui/main.py
```

Docker 入口：

```bash
docker compose up -d --build
```

启动后默认访问：

```text
http://127.0.0.1:8501
```

## 必要运行条件

### 1. Gemini API Key

应用依赖 Google Gemini：

- 聊天/生成：`google.generativeai.GenerativeModel`
- 模型列表：`genai.list_models()`
- 向量嵌入：`models/text-embedding-004`
- 多模态解析：图片/PDF 会调用 Gemini 解析

配置方式二选一：

1. 复制 `data/user_config.example.json` 为 `data/user_config.json`，填入：

   ```json
   {
     "api_key": "YOUR_GEMINI_API_KEY_HERE"
   }
   ```

2. 或设置环境变量：

   ```powershell
   $env:GEMINI_API_KEY="你的 Gemini API Key"
   ```

注意：`data/user_config.json` 已在 `.gitignore` 中忽略，不应提交。

### 2. 能访问 Google Gemini API

README 与代码都提示国内网络通常需要代理。项目代理逻辑：

- 如果已有 `HTTP_PROXY` / `HTTPS_PROXY`，直接使用系统代理；
- 如果没有代理变量，本地源码运行时默认设置为 `http://127.0.0.1:7897`；
- Docker Compose 默认使用：

  ```yaml
  HTTP_PROXY=http://host.docker.internal:7897
  HTTPS_PROXY=http://host.docker.internal:7897
  ```

如果本地代理端口不是 `7897`，需要改为实际端口，例如 `7890`。

### 3. Python 本地运行条件

推荐按 README 使用 Conda 创建 Python 3.10 环境：

```bash
conda create -n gemini_test python=3.10
conda activate gemini_test
pip install -r requirements.txt
streamlit run ui/main.py
```

依赖版本来自 `requirements.txt`：

```text
chromadb==1.3.5
google-generativeai==0.8.5
pandas==2.3.3
pillow==12.0.0
PyYAML==6.0.3
streamlit==1.51.0
watchdog==6.0.0
```

### 4. Docker 运行条件

Docker 方式需要：

- Docker Desktop 已安装并启动；
- Docker daemon 可连接；
- `docker compose` 可用；
- 8501 端口未被占用；
- 如需访问 Gemini，Docker 容器内也必须能通过代理或直连访问 Google API。

Dockerfile 使用：

- `python:3.10.19-slim`
- Debian 清华镜像源
- 系统依赖：`build-essential`、`sqlite3`
- `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

Compose 会挂载：

```text
./data:/app/data
```

因此向量库、上传文件和本地配置会持久化到仓库的 `data/` 目录。

## 本机检查结果

当前仓库克隆路径：

```text
D:\bytedance\ByteDance--Auto_prd_test_agent
```

Git 状态：

- 当前分支：`main`
- 远程：`git@github.com:aaa-wxl/ByteDance--Auto_prd_test_agent.git`
- GitHub SSH 22 端口：可连接

本机工具链：

| 项目 | 检查结果 |
| --- | --- |
| Git | `git version 2.45.1.windows.1` |
| Python 默认版本 | `Python 3.12.7` |
| Pip | `pip 24.2`，位于 `F:\Anaconda` |
| Conda | `conda 24.11.3` |
| Conda 环境 | `base`、`py39env` |
| Python 3.10 环境 | 未发现现成环境 |
| Docker CLI | `Docker version 29.3.1` |
| Docker Compose | `Docker Compose version v5.1.0` |
| Docker daemon | 未连接，Docker Desktop/daemon 当前未启动 |
| 8501 端口 | 可用 |
| `GEMINI_API_KEY` | 未设置 |
| `HTTP_PROXY` / `HTTPS_PROXY` | 未设置 |
| `data/user_config.json` | 不存在 |
| `data/user_config.example.json` | 存在 |
| Gemini API 443 端口直连 | 超时/不可达 |

## 当前缺口

在真正运行前，本机还需要补齐：

1. 准备 Gemini API Key，并通过 `data/user_config.json` 或 `GEMINI_API_KEY` 配置。
2. 配置可访问 Gemini API 的代理；当前本机未设置代理变量，且 Gemini 443 直连超时。
3. 如果走本地源码方式，需要新建 Python 3.10 Conda 环境；当前默认 Python 是 3.12，不建议直接用它跑。
4. 如果走 Docker 方式，需要先启动 Docker Desktop/daemon。
5. 根据实际代理端口同步修改 `docker-compose.yml` 或运行前设置环境变量。

## 未执行事项

本次遵循“先不 run”的要求，没有执行：

- `pip install -r requirements.txt`
- `docker compose up -d --build`
- `streamlit run ui/main.py`
- 任何 Gemini API 业务调用
