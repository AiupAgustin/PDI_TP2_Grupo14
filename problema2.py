import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagenes", "patentes")


def imshow(img, new_fig=True, title=None, color_img=False, blocking=False, colorbar=False, ticks=False):
    if new_fig:
        plt.figure()
    if color_img:
        plt.imshow(img)
    else:
        plt.imshow(img, cmap='gray')
    plt.title(title)
    if not ticks:
        plt.xticks([]), plt.yticks([])
    if colorbar:
        plt.colorbar()
    if new_fig:
        plt.show(block=blocking)


UMBRALES_A = range(60, 220, 5)     # Umbrales para la búsqueda de caracteres en la imagen completa.
UMBRALES_B = range(40, 240, 4)     # Umbrales para la segmentación dentro de la placa.
CHAR_ALTO = (8, 28)                # Alto [px] admisible de un caracter en la imagen original.
CHAR_ANCHO = (3, 16)               # Ancho [px] admisible.
CHAR_ASPECTO = (1.2, 3.5)          # Alto/Ancho (~1.5-3.0 según info, con tolerancia).
CHAR_EXTENT_MIN = 0.2              # Área / área del bounding box (descarta trazos muy finos).
ESCALA = 4                         # Factor de ampliación de la placa recortada.


# A. DETECCIÓN DE LA PLACA

def candidatos_caracter(binaria):
    """Componentes conectadas con geometría compatible con un caracter."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
    cands = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if not (CHAR_ALTO[0] <= h <= CHAR_ALTO[1] and CHAR_ANCHO[0] <= w <= CHAR_ANCHO[1]):
            continue
        if not (CHAR_ASPECTO[0] <= h / w <= CHAR_ASPECTO[1]):
            continue
        if a < 15 or a / (w * h) < CHAR_EXTENT_MIN:
            continue
        cands.append((int(x), int(y), int(w), int(h)))
    return cands


def compatibles(b, ultimo, ref):
    """¿El candidato b puede ser el caracter siguiente a 'ultimo'?"""
    dx = b[0] - (ultimo[0] + ultimo[2])                                  
    dy = abs((b[1] + b[3] / 2) - (ultimo[1] + ultimo[3] / 2))              
    return (abs(b[3] - ref[3]) <= max(2, 0.15 * ref[3])                     
            and dy <= 0.3 * ref[3]                                         
            and 0 <= dx <= 1.2 * ref[3])                                    


def separaciones(cadena):
    return [cadena[k + 1][0] - (cadena[k][0] + cadena[k][2]) for k in range(len(cadena) - 1)]


def buscar_patente(cands, n_car=6):
    """
    Busca la secuencia de n_car candidatos (ordenados por x) que mejor se ajusta a una patente:
    caracteres alineados, de igual altura, con separación regular y un espacio mayor entre los
    dos grupos de 3. Devuelve (puntaje, cadena, lado_faltante).
    Con n_car=5 se admite que falte un caracter (se informa de qué lado falta).
    """
    mejor = None
    for a in cands:
        pila = [[a]]
        while pila:
            cadena = pila.pop()
            if len(cadena) == n_car:
                gaps = separaciones(cadena)
                k = gaps.index(max(gaps))                                   
                otros = [g for j, g in enumerate(gaps) if j != k]
                if n_car == 6:
                    if k != 2 or gaps[2] < 1.5 * max(otros):               
                        continue
                    faltante = None
                else:
                    if k not in (1, 2) or gaps[k] < 1.5 * max(otros):
                        continue
                    faltante = "izquierda" if k == 1 else "derecha"
                puntaje = np.std([q[3] for q in cadena]) + 0.5 * np.std(otros)
                if mejor is None or puntaje < mejor[0]:
                    mejor = (puntaje, cadena, faltante)
                continue
            for b in cands:
                if b[0] > cadena[-1][0] and compatibles(b, cadena[-1], a):
                    pila.append(cadena + [b])
    return mejor


def detectar_placa(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    umbrales_de = {}                       
    for t in UMBRALES_A:
        _, th = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
        for c in candidatos_caracter(th):
            umbrales_de.setdefault(c, []).append(t)
    cands = sorted(umbrales_de)

    res = buscar_patente(cands, 6)
    if res is None:
        res = buscar_patente(cands, 5)
    if res is None:
        return dict(gray=gray, cands=cands, chars=None)
    _, chars, faltante = res

    cx = [q[0] + q[2] / 2 for q in chars]
    cy = [q[1] + q[3] / 2 for q in chars]
    m = (cy[-1] - cy[0]) / (cx[-1] - cx[0])        
    ang = np.arctan(m) * 180 / np.pi               
    h_car = float(np.median([q[3] for q in chars]))
    x0, x1 = chars[0][0], chars[-1][0] + chars[-1][2]
    if faltante is not None:   
        paso = float(np.median(sorted(np.diff(cx))[:3]))
        x0, x1 = (x0 - paso, x1) if faltante == "izquierda" else (x0, x1 + paso)

    xc = (x0 + x1) / 2
    yc = cy[0] + m * (xc - cx[0])
    W = (x1 - x0) * np.sqrt(1 + m**2) + 2 * 1.1 * h_car
    H = 2.2 * h_car

    margen = 0.6 * h_car
    caja = (int(x0 - margen), int(min(q[1] for q in chars) - margen),
            int(x1 + margen), int(max(q[1] + q[3] for q in chars) + margen))

    Wd, Hd = int(W * ESCALA), int(H * ESCALA)
    M = cv2.getRotationMatrix2D((xc, yc), ang, ESCALA)
    M[0, 2] += Wd / 2 - xc   
    M[1, 2] += Hd / 2 - yc
    placa = cv2.warpAffine(gray, M, (Wd, Hd), borderMode=cv2.BORDER_REPLICATE)

    t_ej = int(np.median([np.median(umbrales_de[c]) for c in chars]))   
    return dict(gray=gray, cands=cands, chars=chars, faltante=faltante, angulo=ang, h_car=h_car,
                caja=caja, placa=placa, umbral_ejemplo=t_ej)


# B. SEGMENTACIÓN DE CARACTERES

def segmentar_caracteres(placa, h_car):
    Hd, Wd = placa.shape
    hc = h_car * ESCALA

    franja = np.zeros_like(placa)
    y0, y1 = int(Hd / 2 - 0.62 * hc), int(Hd / 2 + 0.62 * hc)
    franja[y0:y1, :] = 255

    mejor = None
    for t in UMBRALES_B:
        _, th = cv2.threshold(placa, t, 255, cv2.THRESH_BINARY)
        th_f = cv2.bitwise_and(th, franja)
        n, _, stats, _ = cv2.connectedComponentsWithStats(th_f, connectivity=4)
        chars = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if 0.75 * hc <= h <= 1.25 * hc and 1.2 <= h / w <= 5 and a >= 0.15 * w * h:
                chars.append((int(x), int(y), int(w), int(h)))
        chars.sort()

        puntaje = (min(len(chars), 6) - max(0, len(chars) - 6),
                   -np.std([q[3] for q in chars]) if chars else 0)
        if mejor is None or puntaje > mejor[0]:
            mejor = (puntaje, t, th, th_f, chars)
    _, t, th, th_f, chars = mejor
    return dict(umbral=t, binaria=th, franja=th_f, chars=chars)


# Visualización

def mostrar_etapas(nombre, img_rgb, A, B, blocking=True):
    gray = A["gray"]
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(f"{nombre}")

    # --- A ---
    _, th_ej = cv2.threshold(gray, A["umbral_ejemplo"], 255, cv2.THRESH_BINARY)
    cands_img = img_rgb.copy()
    for (x, y, w, h) in A["cands"]:
        cv2.rectangle(cands_img, (x, y), (x + w, y + h), (255, 255, 0), 1)
    sel_img = img_rgb.copy()
    for (x, y, w, h) in A["chars"]:
        cv2.rectangle(sel_img, (x, y), (x + w, y + h), (0, 255, 0), 1)
    placa_img = img_rgb.copy()
    xa, ya, xb, yb = A["caja"]
    cv2.rectangle(placa_img, (xa, ya), (xb, yb), (255, 0, 0), 2)

    ax1 = plt.subplot(3, 3, 1); imshow(img_rgb, new_fig=False, color_img=True, title="Original")
    plt.subplot(3, 3, 2, sharex=ax1, sharey=ax1); imshow(th_ej, new_fig=False, title=f"A. Ejemplo binarización (umbral {A['umbral_ejemplo']})")
    plt.subplot(3, 3, 3, sharex=ax1, sharey=ax1); imshow(cands_img, new_fig=False, color_img=True, title=f"A. Candidatos a caracter (todos los umbrales): {len(A['cands'])}")
    plt.subplot(3, 3, 4, sharex=ax1, sharey=ax1)
    tit = "A. Secuencia de 6 caracteres (2 grupos de 3)" if A["faltante"] is None else f"A. Secuencia de 5 caracteres (falta a la {A['faltante']})"
    imshow(sel_img, new_fig=False, color_img=True, title=tit)
    plt.subplot(3, 3, 5, sharex=ax1, sharey=ax1); imshow(placa_img, new_fig=False, color_img=True, title=f"A. Placa detectada (inclinación {A['angulo']:.1f}°)")
    plt.subplot(3, 3, 6); imshow(A["placa"], new_fig=False, title="A. Placa segmentada y enderezada")

    # --- B ---
    res = cv2.cvtColor(A["placa"], cv2.COLOR_GRAY2RGB)
    for (x, y, w, h) in B["chars"]:
        cv2.rectangle(res, (x, y), (x + w, y + h), (0, 255, 0), 2)
    plt.subplot(3, 3, 7); imshow(B["binaria"], new_fig=False, title=f"B. Binarización (umbral {B['umbral']})")
    plt.subplot(3, 3, 8); imshow(B["franja"], new_fig=False, title="B. Franja de caracteres")
    plt.subplot(3, 3, 9); imshow(res, new_fig=False, color_img=True, title=f"B. Caracteres segmentados: {len(B['chars'])}")
    plt.tight_layout()
    plt.show(block=False)

    # Caracteres individuales
    if B["chars"]:
        fig = plt.figure(figsize=(8, 2.5))
        fig.suptitle(f"{nombre} - B. Caracteres individuales")
        for k, (x, y, w, h) in enumerate(B["chars"]):
            plt.subplot(1, len(B["chars"]), k + 1)
            imshow(B["franja"][y:y + h, x:x + w], new_fig=False, title=str(k + 1))
        plt.show(block=blocking)


def mostrar_resumen(resultados):
    n = len(resultados)
    cols = 3
    filas = (n + cols - 1) // cols
    fig = plt.figure(figsize=(15, 3 * filas))
    fig.suptitle("Resumen: placas detectadas y caracteres segmentados")
    for i, (nombre, img_rgb, A, B) in enumerate(resultados):
        plt.subplot(filas, cols, i + 1)
        if A["chars"] is None:
            imshow(img_rgb, new_fig=False, color_img=True, title=f"{nombre}: NO detectada")
            continue
        res = cv2.cvtColor(A["placa"], cv2.COLOR_GRAY2RGB)
        for (x, y, w, h) in B["chars"]:
            cv2.rectangle(res, (x, y), (x + w, y + h), (0, 255, 0), 2)
        imshow(res, new_fig=False, color_img=True, title=f"{nombre}: {len(B['chars'])} caracteres")
    plt.tight_layout()
    plt.show(block=True)


def main(mostrar_cada_imagen=True):
    resultados = []
    print(f"{'Imagen':10s} {'Placa (x1,y1,x2,y2)':>22s} {'Incl.':>6s} {'Umbral B':>9s}")
    for i in range(1, 13):
        nombre = f"img{i:02d}.png"
        img_rgb = cv2.cvtColor(cv2.imread(os.path.join(CARPETA, nombre), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

        A = detectar_placa(img_rgb)                                   # A
        if A["chars"] is None:
            print(f"{nombre:10s}  -- placa NO detectada --")
            resultados.append((nombre, img_rgb, A, None))
            continue
        B = segmentar_caracteres(A["placa"], A["h_car"])              # B

        print(f"{nombre:10s} {str(A['caja']):>22s} {A['angulo']:5.1f}° {B['umbral']:9d}")
        resultados.append((nombre, img_rgb, A, B))
        if mostrar_cada_imagen:
            mostrar_etapas(nombre, img_rgb, A, B)

    ok = sum(1 for r in resultados if r[3] is not None and len(r[3]["chars"]) == 6)
    print(f"\nPlacas detectadas: {sum(r[3] is not None for r in resultados)}/{len(resultados)} - "
          f"con 6 caracteres segmentados: {ok}/{len(resultados)}")
    mostrar_resumen(resultados)
    return resultados


if __name__ == "__main__":
    main()
