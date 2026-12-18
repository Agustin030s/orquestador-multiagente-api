"""Ingesta: contratos .md -> chunks con metadatos -> Chroma (embeddings de Voyage AI).

1. Se separa cada contrato por SECCIONES (encabezados '## '): así cada chunk
   sabe a qué cláusula pertenece (metadato `seccion`) y la cita es exacta.
2. Cada sección se parte con RecursiveCharacterTextSplitter por TOKENS
   (500 con 50 de solapamiento, contados con tiktoken). Las cláusulas de este
   dataset son cortas, así que casi siempre queda 1 chunk por sección.
3. Al texto que se vectoriza se le antepone "contrato + proveedor + sección":
   un fragmento suelto como "se ajustará cada 3 meses" no dice de QUIÉN es.

Uso:
    python scripts/ingest.py            # no reindexa si la colección ya existe
    python scripts/ingest.py --reindex  # borra y vuelve a indexar
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DATA_DIR, get_settings  # noqa: E402
from llm import ConfigError, describir_error  # noqa: E402
from vectorstore import crear_vectorstore, verificar_modelo  # noqa: E402

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def chunks_de_contrato(ruta: Path) -> list[tuple[str, dict]]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    texto = ruta.read_text(encoding="utf-8")
    contrato_id = re.search(r"\*\*Contrato N\.º:\*\* (CN-\d{4}-\d{3})", texto).group(1)
    proveedor = re.search(r"\*\*Proveedor:\*\* (.+)", texto).group(1).strip()

    salida: list[tuple[str, dict]] = []
    # Cada sección: título + cuerpo hasta el próximo '## '.
    for titulo, cuerpo in re.findall(r"^## (.+?)\n\n(.+?)(?=\n## |\Z)", texto, flags=re.M | re.S):
        for i, trozo in enumerate(splitter.split_text(cuerpo.strip())):
            metadata = {
                "proveedor": proveedor,
                "contrato_id": contrato_id,
                "seccion": titulo.strip(),
                "archivo": ruta.name,
                "es_anexo": titulo.lower().startswith("anexo"),
                "chunk": i,
                "texto_original": trozo,
            }
            contexto = f"Contrato {contrato_id} con {proveedor}. Sección: {titulo.strip()}.\n"
            salida.append((contexto + trozo, metadata))
    return salida


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Indexa los contratos en Chroma con embeddings de Voyage AI.")
    parser.add_argument("--reindex", action="store_true", help="Borra la colección y vuelve a indexar.")
    args = parser.parse_args()
    settings = get_settings()

    archivos = sorted(DATA_DIR.glob("*.md"))
    if not archivos:
        print("No hay contratos. Corré antes: python scripts/generate_contracts.py")
        return 1

    try:
        if args.reindex and settings.chroma_dir.exists():
            shutil.rmtree(settings.chroma_dir)
            print(f"Índice anterior borrado ({settings.chroma_dir.name}/).")
        vs = crear_vectorstore(settings, crear=True)
        existentes = vs._collection.count()
        if existentes:
            verificar_modelo(vs, settings)  # falla claro si el modelo no coincide
            print(f"La colección ya tiene {existentes} chunks (modelo {settings.embedding_model}). "
                  "No se reindexa; usá --reindex para forzarlo.")
            return 0

        textos, metadatos, ids = [], [], []
        for ruta in archivos:
            for texto, meta in chunks_de_contrato(ruta):
                textos.append(texto)
                metadatos.append(meta)
                ids.append(f"{meta['contrato_id']}|{meta['seccion']}|{meta['chunk']}")
        vs.add_texts(texts=textos, metadatas=metadatos, ids=ids)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - mensaje claro, sin traceback ni secretos
        print(f"ERROR al indexar: {describir_error(exc)}")
        return 1

    print(f"Indexados {len(textos)} chunks de {len(archivos)} contratos en {settings.chroma_dir.name}/ "
          f"(colección '{settings.collection_name}', embeddings {settings.embedding_model}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
