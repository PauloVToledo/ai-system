import requests
import json

url = "http://127.0.0.1:8000/api/chat/stream"
payload = {"pregunta": "¿De qué trata la segunda parte del libro?"}

print("🤖 IA Pensando...\n")

# Hacemos la petición con stream=True para mantener la conexión abierta
with requests.post(url, json=payload, stream=True) as response:
    # iter_lines() lee la respuesta del servidor a medida que llega en tiempo real
    for linea in response.iter_lines():
        if linea:
            linea_str = linea.decode("utf-8")

            # El estándar SSE siempre envía datos con el prefijo "data: "
            if linea_str.startswith("data: "):
                datos_crudos = linea_str.replace("data: ", "")

                # Nuestra señal de que el LLM terminó de hablar
                if datos_crudos == "[DONE]":
                    break

                # Parseamos el JSON que nos manda FastAPI
                datos = json.loads(datos_crudos)

                if datos["tipo"] == "token":
                    # Imprimimos la palabra sin salto de línea (end="")
                    # y forzamos que se muestre en pantalla (flush=True)
                    print(datos["texto"], end="", flush=True)

print("\n\n✅ ¡Flujo terminado!")
