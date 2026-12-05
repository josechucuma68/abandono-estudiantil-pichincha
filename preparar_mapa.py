import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from shapely.geometry import shape, mapping
from shapely.ops import unary_union

RUTA = Path(__file__).resolve().parent
CSV = RUTA / 'predicciones_2024_2025.csv'
DEST = RUTA / 'pichincha_parroquias.geojson'

FUENTES = [
    (
        'Capa nacional de referencia (ArcGIS; procedencia INEC declarada)',
        'https://services7.arcgis.com/iFGeGXTAJXnjq0YN/ArcGIS/rest/services/Parroquias_del_Ecuador/FeatureServer/0',
        "DPA_PARROQ LIKE '17%'",
        'DPA_PARROQ'
    ),
    (
        'Geoportal del Distrito Metropolitano de Quito',
        'https://geoquito.quito.gob.ec/server/rest/services/Hosted/Parroquias_DMQ/FeatureServer/0',
        '1=1',
        'dpa_parroq'
    )
]

def consultar(url, where, campo):
    respuesta = requests.get(
        url + '/query',
        params={
            'where': where,
            'outFields': campo,
            'returnGeometry': 'true',
            'outSR': 4326,
            'f': 'geojson',
            'resultRecordCount': 1000
        },
        timeout=60
    )

    respuesta.raise_for_status()
    contenido = respuesta.json()

    if (
        contenido.get('type') != 'FeatureCollection'
        or contenido.get('error')
        or contenido.get('exceededTransferLimit')
        or contenido.get('properties', {}).get('exceededTransferLimit')
    ):
        raise ValueError(
            'Respuesta incompleta o incompatible con GeoJSON: '
            + str(contenido.get('error', ''))
        )

    grupos = {}

    for elemento in contenido.get('features', []):
        propiedades = {
            str(k).lower(): v
            for k, v in elemento.get('properties', {}).items()
        }

        codigo = str(
            propiedades.get(campo.lower(), '')
        ).strip().removesuffix('.0')

        if (
            len(codigo) != 6
            or not codigo.isdigit()
            or not codigo.startswith('17')
            or not elemento.get('geometry')
        ):
            continue

        geometria = shape(elemento['geometry'])

        if geometria.is_empty or geometria.geom_type not in (
            'Polygon', 'MultiPolygon'
        ):
            continue

        if not geometria.is_valid:
            geometria = geometria.buffer(0)

        if not geometria.is_empty and geometria.geom_type in (
            'Polygon', 'MultiPolygon'
        ):
            x1, y1, x2, y2 = geometria.bounds

            if -81 < x1 <= x2 < -76 and -3 < y1 <= y2 < 2:
                grupos.setdefault(codigo, []).append(geometria)

    return {
        codigo: unary_union(geometrias)
        for codigo, geometrias in grupos.items()
    }


def main():
    datos = pd.read_csv(
        CSV,
        dtype={'Cod_Parroquia': str, 'Cod_Canton': str}
    )

    requeridos = set(datos['Cod_Parroquia'])

    nombres = (
        datos.drop_duplicates('Cod_Parroquia')
        .set_index('Cod_Parroquia')['Parroquia']
        .to_dict()
    )

    geometrias = {}
    origen = {}
    reportes = []

    for nombre, url, where, campo in FUENTES:
        try:
            lote = consultar(url, where, campo)

            if 'Geoportal' in nombre:
                lote = {
                    codigo: geometria
                    for codigo, geometria in lote.items()
                    if codigo.startswith('1701')
                }

            if not lote:
                raise ValueError('No se recuperaron polígonos válidos.')

            for codigo, geometria in lote.items():
                geometrias[codigo] = geometria
                origen[codigo] = nombre

            reportes.append({
                'fuente': nombre,
                'url': url,
                'poligonos_por_codigo': len(lote),
                'estado': 'OK'
            })

            print(f'{nombre}: {len(lote)} códigos')

        except Exception as error:
            reportes.append({
                'fuente': nombre,
                'url': url,
                'estado': 'ERROR',
                'detalle': str(error)
            })

            print(f'{nombre}: {error}')

    urbanos = [
        geometria
        for codigo, geometria in geometrias.items()
        if codigo.startswith('1701')
        and 1 <= int(codigo[-2:]) <= 32
    ]

    if '170150' in geometrias and urbanos:
        residual = geometrias['170150'].difference(
            unary_union(urbanos)
        )

        if (
            residual.is_empty
            or residual.geom_type not in ('Polygon', 'MultiPolygon')
            or residual.area < 1e-8
        ):
            geometrias.pop('170150')
            origen.pop('170150')

        else:
            geometrias['170150'] = residual
            origen['170150'] += ' (cabecera residual no asignada)'

    if not geometrias:
        print('No se obtuvo cartografía nueva.')
        print('Se conserva el archivo anterior, si existe.')
        return 1

    if DEST.exists():
        try:
            anterior = json.loads(DEST.read_text(encoding='utf-8'))

            codigos_anteriores = {
                elemento['properties']['codigo']
                for elemento in anterior['features']
            }

            if len(codigos_anteriores & requeridos) > len(
                set(geometrias) & requeridos
            ):
                print('La descarga nueva tiene menor cobertura.')
                print('Se conserva la cartografía anterior.')
                return 0

        except Exception:
            pass

    elementos = [
        {
            'type': 'Feature',
            'properties': {
                'codigo': codigo,
                'nombre': nombres.get(codigo, codigo),
                'fuente': origen[codigo]
            },
            'geometry': mapping(geometria)
        }
        for codigo, geometria in sorted(geometrias.items())
    ]

    cartografia = {
        'type': 'FeatureCollection',
        'features': elementos
    }

    DEST.write_text(
        json.dumps(
            cartografia,
            ensure_ascii=False,
            separators=(',', ':')
        ),
        encoding='utf-8'
    )

    faltantes = sorted(requeridos - set(geometrias))
    cubiertos = len(requeridos & set(geometrias))
    cobertura = cubiertos / len(requeridos) * 100

    informe = {
        'fecha_descarga_utc': datetime.now(timezone.utc).isoformat(),
        'fuentes': reportes,
        'codigos_requeridos': len(requeridos),
        'codigos_cubiertos': cubiertos,
        'faltantes': [
            {'codigo': codigo, 'nombre': nombres[codigo]}
            for codigo in faltantes
        ],
        'nota': (
            'Cartografía de referencia; correspondencia exacta por código, '
            'no equivalencia histórica garantizada.'
        )
    }

    (RUTA / 'informe_cartografia.json').write_text(
        json.dumps(informe, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )

    print(f'Cobertura cartográfica: {cubiertos}/{len(requeridos)} ({cobertura:.2f} %)')

    for codigo in faltantes:
        print('Sin geometría:', codigo, nombres[codigo])

    print('Archivo:', DEST)

    return 0


if __name__ == '__main__':
    sys.exit(main())
