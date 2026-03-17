from fastapi import FastAPI
from pydantic import BaseModel
import phoenix as px
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import LanceDB
import lancedb
import os
import time

# ==========================================
# 1. OBSERVABILIDAD
# ==========================================
session = px.launch_app()
tracer_provider = register()
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

# ==========================================
# 2. INFRAESTRUCTURA RAG Y LLM
# ==========================================
db_path = os.path.join(os.getcwd(), ".lancedb")
db = lancedb.connect(db_path)

llm = OllamaLLM(model="llama3")
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = LanceDB(connection=db, table_name="documentos_rag", embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})

# ==========================================
# 3. BACKEND (FastAPI con Caché Semántico)
# ==========================================
app = FastAPI(title="AI Research Assistant - Caching")


class ChatRequest(BaseModel):
    pregunta: str


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    inicio = time.time()  # ⏱️ Iniciamos el cronómetro

    # --- PASO 1: VECTORIZAR LA PREGUNTA ---
    # Convertimos la pregunta actual en números para buscar similitudes
    vector_pregunta = embeddings.embed_query(request.pregunta)

    # --- PASO 2: REVISAR EL CACHÉ SEMÁNTICO ---
    # Un umbral de distancia bajo significa que las preguntas deben ser MUY parecidas
    UMBRAL_DISTANCIA = 0.25

    try:
        tabla_cache = db.open_table("semantic_cache")
        # Buscamos la pregunta más parecida en nuestro historial
        resultados = tabla_cache.search(vector_pregunta).limit(1).to_list()

        if resultados and resultados[0]["_distance"] < UMBRAL_DISTANCIA:
            tiempo_total = round(time.time() - inicio, 3)
            print(f"⚡ ¡CACHE HIT! Respondido en {tiempo_total} segundos.")
            return {
                "pregunta": request.pregunta,
                "respuesta": resultados[0]["respuesta"],
                "origen": "CACHE_SEMANTICO (Ahorro de LLM)",
                "latencia_segundos": tiempo_total,
                "distancia_matematica": round(resultados[0]["_distance"], 3),
            }
    except Exception:
        # Si la tabla no existe aún, ignoramos y seguimos
        pass

    # --- PASO 3: CACHE MISS (Ejecutar RAG normal) ---
    print("🐢 CACHE MISS. Despertando al LLM...")

    documentos_recuperados = retriever.invoke(request.pregunta)
    contexto_extraido = "\n\n".join(
        [doc.page_content for doc in documentos_recuperados]
    )

    prompt = PromptTemplate.from_template(
        "Usa EXCLUSIVAMENTE este contexto para responder:\n{contexto}\n\nPREGUNTA: {pregunta}\nRESPUESTA:"
    )
    chain = prompt | llm

    respuesta = chain.invoke(
        {"contexto": contexto_extraido, "pregunta": request.pregunta}
    )

    # --- PASO 4: GUARDAR EN CACHÉ PARA LA PRÓXIMA VEZ ---
    nuevo_registro = [
        {
            "vector": vector_pregunta,  # Guardamos el vector de la pregunta
            "pregunta": request.pregunta,  # Guardamos el texto original
            "respuesta": respuesta,  # Guardamos la respuesta del LLM
        }
    ]

    if "semantic_cache" in db.table_names():
        tabla_cache = db.open_table("semantic_cache")
        tabla_cache.add(nuevo_registro)
    else:
        db.create_table("semantic_cache", data=nuevo_registro)

    tiempo_total = round(time.time() - inicio, 3)
    print(f"✅ RAG Completado en {tiempo_total} segundos. Guardado en caché.")

    return {
        "pregunta": request.pregunta,
        "respuesta": respuesta,
        "origen": "LLM_GENERACION_NUEVA",
        "latencia_segundos": tiempo_total,
    }


# uvicorn main:app --reload
