import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import LanceDB
import lancedb

# 1. CARGA DEL DOCUMENTO
pdf_path = "documento.pdf"
print(f"📄 Cargando documento: {pdf_path}...")
loader = PyPDFLoader(pdf_path)
documentos = loader.load()

# 2. CHUNKING (División de texto)
# Aquí decides cuánta memoria contextual le das al modelo por cada fragmento.
print("✂️ Dividiendo el texto en chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Cantidad de caracteres por fragmento
    chunk_overlap=200,  # Superposición para no cortar ideas por la mitad
)
chunks = text_splitter.split_documents(documentos)
print(f"✅ Documento dividido en {len(chunks)} fragmentos.")

# 3. EMBEDDINGS (Vectorización)
# Usamos el modelo ligero que descargamos específicamente para matemáticas vectoriales
print("🧠 Inicializando motor de Embeddings (nomic-embed-text)...")
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. GUARDADO EN BASE DE DATOS VECTORIAL (LanceDB)
print("💾 Guardando vectores en LanceDB...")
db_path = os.path.join(os.getcwd(), ".lancedb")
db = lancedb.connect(db_path)

# Creamos o abrimos una tabla llamada 'documentos_rag'
tabla_nombre = "documentos_rag"

# LanceDB a través de LangChain automatiza la vectorización y el guardado
vector_store = LanceDB.from_documents(
    documents=chunks, embedding=embeddings, connection=db, table_name=tabla_nombre
)

print("🚀 ¡Ingesta completada con éxito! La IA ahora tiene memoria de este documento.")
