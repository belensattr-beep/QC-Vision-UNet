"""Convierte anotaciones de LabelMe en las tres mascaras PNG por vista que pide el proyecto.

Entrada : data/raw/PIEZA/vNN_diffuse.json y/o vNN_raking.json (LabelMe los guarda junto a la foto).
Salida  : data/masks/PIEZA/vNN_rebaba.png, vNN_chatter.png, vNN_rayadura.png
          (monocanal, 8 bits, fondo 0, defecto 255, mismo tamano que la foto).

Las dos luces estan alineadas, asi que si una vista tiene JSON en ambas luces se unen.
Uso:
    python labelme_a_mascaras.py data
    python labelme_a_mascaras.py data --sanas P02 P05      # piezas confirmadas como sanas
    python labelme_a_mascaras.py data --sanas-vistas pieza_01/par_ab12 pieza_01/par_cd34   # vistas sanas sueltas
    python labelme_a_mascaras.py data --grosor 3 --sobrescribir
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CLASES = ("rebaba", "chatter", "rayadura")
LUCES = ("diffuse", "raking")


def dibujar(mascara, forma, grosor):
    puntos = np.round(np.array(forma["points"], dtype=np.float64)).astype(np.int32)
    tipo = forma.get("shape_type", "polygon")
    if tipo == "polygon":
        cv2.fillPoly(mascara, [puntos], 255)
    elif tipo in ("linestrip", "line"):
        cv2.polylines(mascara, [puntos], False, 255, thickness=grosor, lineType=cv2.LINE_8)
    elif tipo == "rectangle":
        (x1, y1), (x2, y2) = puntos[0], puntos[1]
        cv2.rectangle(mascara, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness=-1)
    elif tipo == "circle":
        centro, borde = puntos[0], puntos[1]
        radio = int(round(float(np.hypot(*(borde - centro)))))
        cv2.circle(mascara, (int(centro[0]), int(centro[1])), radio, 255, thickness=-1)
    else:
        raise ValueError(f"Tipo de forma no soportado: {tipo}")


def tamano_foto(ruta_json):
    foto = ruta_json.with_suffix(".png")
    if not foto.exists():
        raise FileNotFoundError(f"No esta la foto {foto}")
    imagen = cv2.imread(str(foto), cv2.IMREAD_UNCHANGED)
    if imagen is None:
        raise ValueError(f"No se pudo leer {foto}")
    return imagen.shape[0], imagen.shape[1]


def mascaras_de(jsons, grosor):
    """Devuelve dict clase -> mascara uint8 uniendo todos los JSON de una vista."""
    alto = ancho = None
    resultado = {}
    for ruta in jsons:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        h, w = tamano_foto(ruta)
        if (datos.get("imageHeight"), datos.get("imageWidth")) != (h, w):
            raise ValueError(f"{ruta.name}: el JSON dice {datos.get('imageHeight')}x{datos.get('imageWidth')} "
                             f"pero la foto mide {h}x{w}")
        if alto is None:
            alto, ancho = h, w
            resultado = {c: np.zeros((alto, ancho), np.uint8) for c in CLASES}
        elif (alto, ancho) != (h, w):
            raise ValueError(f"{ruta.name}: las dos luces tienen distinto tamano")
        for forma in datos.get("shapes", []):
            etiqueta = forma.get("label", "").strip().lower()
            if etiqueta not in CLASES:
                raise ValueError(f"{ruta.name}: etiqueta desconocida '{forma.get('label')}'. Validas: {CLASES}")
            dibujar(resultado[etiqueta], forma, grosor)
    return resultado


def guardar(destino, vista, mascaras, sobrescribir):
    destino.mkdir(parents=True, exist_ok=True)
    for clase in CLASES:
        ruta = destino / f"{vista}_{clase}.png"
        if ruta.exists() and not sobrescribir:
            raise FileExistsError(f"{ruta} ya existe (usa --sobrescribir)")
        if not cv2.imwrite(str(ruta), mascaras[clase]):
            raise OSError(f"No se pudo escribir {ruta}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="carpeta data")
    ap.add_argument("--grosor", type=int, default=3, help="grosor en px de lineas (rayaduras); igual para todo el dataset")
    ap.add_argument("--sanas", nargs="*", default=[], help="piezas sanas: las vistas sin JSON reciben mascaras en negro")
    ap.add_argument("--sanas-vistas", nargs="*", default=[], metavar="PIEZA/VISTA",
                    help="vistas concretas sin defectos (en ambas luces), aunque la pieza tenga defectos en otras vistas")
    ap.add_argument("--sobrescribir", action="store_true")
    args = ap.parse_args()
    if args.grosor < 1:
        ap.error("--grosor debe ser >= 1")

    raw = args.root / "raw"
    if not raw.is_dir():
        ap.error(f"No existe {raw}")
    sanas = {s.casefold() for s in args.sanas}
    sanas_vistas = {s.replace("\\", "/").casefold() for s in args.sanas_vistas}
    hechas = pendientes = 0
    errores = []

    for pieza in sorted(p for p in raw.iterdir() if p.is_dir()):
        es_sana = pieza.name.casefold() in sanas
        vistas = {f.stem.removesuffix("_" + luz) for luz in LUCES for f in pieza.glob(f"*_{luz}.png")}
        for vista in sorted(vistas):
            jsons = [pieza / f"{vista}_{luz}.json" for luz in LUCES if (pieza / f"{vista}_{luz}.json").exists()]
            vista_sana = es_sana or f"{pieza.name}/{vista}".casefold() in sanas_vistas
            try:
                if jsons:
                    mascaras = mascaras_de(jsons, args.grosor)
                    if vista_sana and any(m.any() for m in mascaras.values()):
                        raise ValueError(f"{pieza.name}/{vista}: se declaro sana pero tiene defectos anotados")
                elif vista_sana:
                    h, w = tamano_foto(pieza / f"{vista}_{LUCES[0]}.json")
                    mascaras = {c: np.zeros((h, w), np.uint8) for c in CLASES}
                else:
                    pendientes += 1
                    print(f"SIN ETIQUETAR: {pieza.name}/{vista}")
                    continue
                guardar(args.root / "masks" / pieza.name, vista, mascaras, args.sobrescribir)
                hechas += 1
                resumen = ", ".join(f"{c}={int((m > 0).sum())}px" for c, m in mascaras.items())
                print(f"OK {pieza.name}/{vista}: {resumen}")
            except (ValueError, FileNotFoundError, FileExistsError, OSError) as e:
                errores.append(str(e))
                print(f"ERROR {e}", file=sys.stderr)

    print(f"\nVistas convertidas: {hechas} | sin etiquetar: {pendientes} | errores: {len(errores)}")
    sys.exit(1 if errores else 0)


if __name__ == "__main__":
    main()
