# 🧠 AI Research Assistant (Local RAG System)

# Desarrollado como prueba de concepto de Arquitectura y Sistemas de IA

Un backend de Inteligencia Artificial corporativo construido desde cero para ejecutar flujos **RAG (Retrieval-Augmented Generation)** de forma 100% local y autónoma.

Este proyecto demuestra la implementación de un sistema de IA eficiente, priorizando la privacidad de los datos, la reducción de latencia (TTFT) y la optimización de recursos computacionales (RAM/CPU) sin depender de APIs de pago comerciales.

## 🚀 Arquitectura y Decisiones de Diseño (El "Por Qué")

A diferencia de los envoltorios simples de APIs de OpenAI o Anthropic, este proyecto aborda los verdaderos desafíos de la Ingeniería de Sistemas de IA en producción.

### 1. Ingesta de Datos y Chunking (Flujo Batch)

- **Decisión:** Uso de `RecursiveCharacterTextSplitter` con solapamiento (_overlap_).
- **El Porqué:** Los LLMs tienen ventanas de contexto limitadas y consumen RAM proporcionalmente al texto ingresado. Partir los PDFs en fragmentos (chunks) de 1000 caracteres con 200 de solapamiento asegura que el modelo reciba solo la información matemáticamente más relevante, sin perder el contexto de las oraciones cortadas, evitando desbordamientos de memoria (OOM).

### 2. Base de Datos Vectorial Local (LanceDB)

- **Decisión:** Uso de `LanceDB` integrado (Serverless) en lugar de soluciones basadas en contenedores como Qdrant o Milvus.
- **El Porqué:** Maximizar los recursos disponibles. Al eliminar el _overhead_ de Docker (que consume ~2GB de RAM), se libera memoria vital para que el LLM local pueda operar fluidamente en máquinas con 16GB de RAM. LanceDB persiste los vectores directamente en el sistema de archivos local de forma altamente optimizada.

### 3. Modelos Locales y Cuantizados (Ollama)

- **Decisión:** Separación de responsabilidades: `nomic-embed-text` para vectorización y `llama3` (8B) para razonamiento.
- **El Porqué:** Usar un LLM gigante para generar embeddings es ineficiente. Se utiliza un modelo especializado y ligero para matemáticas vectoriales, y un modelo cuantizado a 4-bits para la inferencia, logrando un balance perfecto entre inteligencia artificial y viabilidad de hardware.

### 4. Caché Semántico (Optimización de Latencia y Costos)

- **Decisión:** Implementación de un Caché Semántico con un umbral de distancia del 0.25 (Similitud del 75%+).
- **El Porqué:** En entornos de producción corporativos, muchas preguntas son conceptualmente idénticas aunque cambie su redacción. En lugar de despertar al LLM y gastar CPU/GPU en cada petición, la pregunta se vectoriza e intercepta. Si hay un _Cache Hit_, la respuesta pasa de tardar ~8 segundos a **<0.05 segundos**, reduciendo el costo computacional a cero.

### 5. Streaming (Server-Sent Events)

- **Decisión:** Respuestas asíncronas token a token.
- **El Porqué:** Optimización extrema de la métrica **TTFT (Time To First Token)**. En lugar de bloquear la conexión esperando a que el modelo termine toda la respuesta, el usuario recibe el texto a medida que se genera, transformando radicalmente la percepción de velocidad y UX.

### 6. Observabilidad (Arize Phoenix & OpenTelemetry)

- **Decisión:** Instrumentación completa de LangChain con OpenInference.
- **El Porqué:** Un sistema de IA no puede ser una "caja negra". La observabilidad permite auditar el _Trace_ completo, ver los prompts exactos inyectados por el RAG, contabilizar el gasto de tokens y medir la latencia de cada nodo en el pipeline para depurar alucinaciones.

---

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3.12+
- **Framework API:** FastAPI & Uvicorn (Asíncrono)
- **Orquestador IA:** LangChain (`langchain-ollama`)
- **Base de Datos Vectorial:** LanceDB
- **Motor LLM Local:** Ollama
- **Observabilidad:** Arize Phoenix

---

## ⚙️ Instalación y Configuración

### Prerrequisitos

1. Memoria RAM mínima recomendada: 16 GB.
2. [Ollama](https://ollama.com/) instalado en el sistema.
3. Python 3.12 o 3.13 instalado.

### Paso 1: Descargar los Modelos

Abre una terminal y descarga los modelos base a través de Ollama:

```bash
ollama run llama3
ollama pull nomic-embed-text
```
