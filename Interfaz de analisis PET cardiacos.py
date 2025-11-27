# Saúl Lobato Santana   2025
#Interfaz gráfica con las siguientes herramientas
    # 1) PET – Contorno & Polar
    # 2) Cuantificar (PET)  -> TAC y Área vs TIEMPO (usa metadatos DICOM: Actual Frame Duration / Number of Slices)
    # 3) CT – Perfil     -> Perfil en ventana externa
#Para el análisis de estudios de imágenes médicas de miocardio con ^13N amoniaco

import os
import io
import csv
import cv2
import pydicom
import numpy as np
from datetime import datetime, date, time as dtime, timedelta

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from PIL import Image
import PySimpleGUI as sg

sg.theme("DarkBlue")

# -------------------------
# Rutas por paciente (PET) - REPOSO
# -------------------------
rutas_pacientes_pet = {
    'Paciente_1': 'D:/Imagenes_dicom/Paciente_1/SE000003',
    'Paciente_2': 'D:/Imagenes_dicom/Paciente_2/SE000002',
    'Paciente_3': 'D:/Imagenes_dicom/Paciente_3/SE000002',
    'Paciente_4': 'D:/Imagenes_dicom/Paciente_4/SE000002'
}

# -------------------------
# Rutas por paciente (PET) - ESTRÉS  
# -------------------------
rutas_pacientes_pet_estres = {
    'Paciente_1': 'D:/Imagenes_dicom/Paciente_1/SE000011',
    'Paciente_2': 'D:/Imagenes_dicom/Paciente_2/SE000009',
    'Paciente_3': 'D:/Imagenes_dicom/Paciente_3/SE000010',
    'Paciente_4': 'D:/Imagenes_dicom/Paciente_4/SE000009'
}

# -------------------------
# Rutas por paciente (CT)
# -------------------------
rutas_pacientes_ct = {
    'Paciente_1': 'D:/Imagenes_dicom/Paciente_1/SE000002',
    'Paciente_2': 'D:/Imagenes_dicom/Paciente_2/SE000001',
    'Paciente_3': 'D:/Imagenes_dicom/Paciente_3/SE000001',
    'Paciente_4': 'D:/Imagenes_dicom/Paciente_4/SE000001'
}

# ========================= utilidades =========================
def _ensure_dir(path_folder: str):
    if path_folder and not os.path.isdir(path_folder):
        os.makedirs(path_folder, exist_ok=True)

def parse_int(s):
    try:
        return int(str(s).strip())
    except:
        return None

def _clean_digits(s: str) -> str:
    return ''.join(ch for ch in str(s) if ch.isdigit() or ch == '.')

def parse_dicom_date(s):
    if not s:
        return None
    s = _clean_digits(s)
    if len(s) >= 8:
        y, m, d = int(s[0:4]), int(s[4:6]), int(s[6:8])
        return date(y, m, d)
    return None

def parse_dicom_time(s):
    if not s:
        return None
    s = _clean_digits(s)
    if not s:
        return None
    core = s.split('.')[0].ljust(6, '0')
    hh, mm, ss = int(core[0:2]), int(core[2:4]), int(core[4:6])
    micros = 0
    if '.' in s:
        frac = (s.split('.')[1] + '000000')[:6]
        micros = int(frac)
    try:
        return dtime(hh, mm, ss, micros)
    except ValueError:
        return None

def pick_datetime_from_ds(ds):
    # Orden de preferencia para *absolutos* (cuando varían entre cortes)
    pairs = [
        ('ImageDate', 'ImageTime'),           # (0008,0023)/(0008,0033)
        ('AcquisitionDate', 'AcquisitionTime'),
        ('ContentDate', 'ContentTime'),
        ('SeriesDate', 'SeriesTime'),
        ('StudyDate', 'StudyTime'),
    ]
    for dtag, ttag in pairs:
        d = parse_dicom_date(getattr(ds, dtag, None))
        t = parse_dicom_time(getattr(ds, ttag, None))
        if d and t:
            return datetime.combine(d, t)
        if t and d is None:
            return datetime.combine(date(2000, 1, 1), t)
    return None

# ---------------------- CÁLCULO DE TIEMPOS ----------------------
def _total_cortes_from_meta(ds0, pt_all_files):
    # (0054,0081) Number of Slices si existe; si no, el número de archivos PT*
    try:
        n_meta = int(getattr(ds0, 'NumberOfSlices', 0))
    except Exception:
        n_meta = 0
    return n_meta if n_meta > 0 else len(pt_all_files)

def _actual_frame_duration_s(ds0, dsl):
    # 0018,1242 Actual Frame Duration (msec). Puede venir en el primero o último.
    for ds in (ds0, dsl):
        try:
            afd = float(getattr(ds, 'ActualFrameDuration', 0))
            if afd > 0:
                return afd / 1000.0
        except Exception:
            pass
    return None

def compute_time_grid_seconds(pt_all_files, sel_indices):
    """
    Devuelve:
      tiempos_sel_s: lista de tiempos (s) desde inicio del estudio para los índices seleccionados
      tiempo_por_corte: (s)
      dur_total: duración total estimada (s)
      metodo: texto aclarando cómo se obtuvo
    Lógica:
      1) Si hay variación real de tiempos entre cortes (Image/Acq/Content/Series), usa min..max.
      2) Si NO hay variación (caso estático), usa Actual Frame Duration / NumberOfSlices.
      3) Si tampoco hay AFD, último recurso: 1 s por corte.
    """
    total = len(pt_all_files)
    if total == 0:
        return [float(i) for i in sel_indices], 1.0, 0.0, "fallback vacío"

    # leer solo cabeceras, sin pixeles
    dsets = []
    for f in pt_all_files:
        try:
            dsets.append(pydicom.dcmread(f, stop_before_pixels=True))
        except Exception:
            dsets.append(None)

    # lista de datetimes válidos por corte (si cambian entre sí)
    dts = []
    for ds in dsets:
        if ds is None:
            dts.append(None)
            continue
        dts.append(pick_datetime_from_ds(ds))

    # ¿Hay variación real?
    dts_valid = [dt for dt in dts if dt is not None]
    if len(dts_valid) >= 2:
        dt_min, dt_max = min(dts_valid), max(dts_valid)
        if dt_max < dt_min:
            dt_max = dt_max + timedelta(days=1)
        dur_total = (dt_max - dt_min).total_seconds()
        if dur_total > 0.0:
            # usar los datetimes por corte
            tiempos_sel_s = []
            for idx in sel_indices:
                dt = dts[idx]
                if dt is None:
                    # si falta alguno, aproxima por posición
                    tiempos_sel_s.append((idx - min(sel_indices)) * (dur_total / (total - 1)))
                else:
                    if dt < dt_min:
                        dt = dt + timedelta(days=1)
                    tiempos_sel_s.append((dt - dt_min).total_seconds())
            tpc = dur_total / float(max(1, total - 1))
            return tiempos_sel_s, tpc, dur_total, "fechas reales (Image/Acq/Content/Series)"
        # si dur_total == 0, caemos a AFD…

    # Caso ESTÁTICO → usar AFD y NumberOfSlices
    ds0 = dsets[0]; dsl = dsets[-1]
    afd_s = _actual_frame_duration_s(ds0, dsl)  # puede ser None
    total_cortes = _total_cortes_from_meta(ds0, pt_all_files)
    if afd_s is not None and total_cortes > 0:
        tpc = afd_s / float(total_cortes)             # tiempo por corte
        tiempos_sel_s = [i * tpc for i in sel_indices]  # desde inicio del estudio
        return tiempos_sel_s, tpc, afd_s, "AFD/NumberOfSlices (estático)"

    # Último recurso: 1 s por corte
    tpc = 1.0
    tiempos_sel_s = [i * tpc for i in sel_indices]
    return tiempos_sel_s, tpc, tpc * total, "fallback 1s/corte"

# ================= PET – visor con contorno/polar =================
pet_archivos = []         # selección
pet_all_archivos = []     # todos los PT*
pet_sel_indices = []      # índices globales de la selección
pet_idx = 0

# Modalidad PET (Reposo/Estrés) – variable global sincronizada entre pestañas  
current_pet_modalidad = "Reposo"

PET_TMIN = 20000
PET_TMAX = 25000

def _pet_encontrar_roi_largest(matriz_pixeles):
    mask = np.logical_and(matriz_pixeles >= PET_TMIN, matriz_pixeles <= PET_TMAX).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, np.zeros_like(matriz_pixeles, dtype=np.uint8)
    largest = max(contours, key=cv2.contourArea)
    roi = np.zeros_like(matriz_pixeles, dtype=np.uint8)
    cv2.drawContours(roi, [largest], -1, 255, thickness=cv2.FILLED)
    return largest, roi

def pet_mostrar_imagen(window, idx, total):
    archivo = pet_archivos[idx]
    ds = pydicom.dcmread(archivo)
    arr = ds.pixel_array
    rescale_slope = float(getattr(ds, 'RescaleSlope', 1.0))

    largest_contour, roi = _pet_encontrar_roi_largest(arr)
    if largest_contour is not None:
        intensidad_media = float(np.mean(arr[roi > 0]) * rescale_slope)
    else:
        intensidad_media = float(np.mean(arr) * rescale_slope)

    colormap = plt.cm.rainbow
    norm = plt.Normalize(vmin=arr.min(), vmax=arr.max())
    img_col = colormap(norm(arr))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img_col)
    if largest_contour is not None:
        ax.plot(largest_contour[:, 0, 0], largest_contour[:, 0, 1], color='r', linewidth=2)
    ax.set_axis_off()
    ax.set_title(
        f'Imagen {idx+1} de {total} | PET ROI ({current_pet_modalidad})\n'
        f'Concentración de Actividad Media (Bq/mL): {intensidad_media:.2f}',
        fontsize=12
    )
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    window['-PET-IMG-'].update(data=buf.getvalue())
    window['-PET-LBL-'].update(f'Imagen {idx+1}/{total}')

def pet_mostrar_mapa_polar(window):
    if not pet_archivos:
        sg.popup('Primero carga un rango PET.')
        return
    archivo = pet_archivos[pet_idx]
    ds = pydicom.dcmread(archivo)
    arr = ds.pixel_array
    rescale_slope = float(getattr(ds, 'RescaleSlope', 1.0))
    largest_contour, roi = _pet_encontrar_roi_largest(arr)
    if largest_contour is None:
        sg.popup("No se detectó ROI en esta imagen.")
        return
    y, x = np.where(roi > 0)
    vals = arr[roi > 0] * rescale_slope
    cx, cy = np.mean(x), np.mean(y)
    theta = np.arctan2(y - cy, x - cx)
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='polar')
    norm = plt.Normalize(vmin=np.min(vals), vmax=np.max(vals))
    sc = ax.scatter(theta, r, c=vals, cmap='rainbow', norm=norm, alpha=0.75, s=5)
    cb = plt.colorbar(sc, ax=ax, pad=0.12); cb.set_label('Intensidad (Bq/mL)')
    ax.set_title(f'Mapa Polar (Bq/mL) en ROI – {current_pet_modalidad}', pad=18)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight')
    plt.close(fig)
    window['-PET-IMG-'].update(data=buf.getvalue())
    window['-PET-LBL-'].update('Mapa Polar')

# ================= CT – Perfil (ventana externa) =================
ct_archivos, ct_idx = [], 0
ct_fig = ct_ax = ct_fig_agg = None
ct_line_start = ct_line_end = None
ct_ds = None
ct_arr = None
show_perfil = True
perfil_fig_ext = perfil_ax_ext = None
CT_WL = 50; CT_WW = 350

def embed_figure_in_canvas(fig, canvas_elem):
    canvas = canvas_elem.TKCanvas
    agg = FigureCanvasTkAgg(fig, canvas)
    agg.draw()
    agg.get_tk_widget().pack(side='top', fill='both', expand=1)
    return agg

def _clamp(v, lo, hi): return max(lo, min(hi, v))

def _ensure_external_profile_window():
    global perfil_fig_ext, perfil_ax_ext
    need_new = False
    if perfil_fig_ext is None:
        need_new = True
    else:
        try:
            alive = perfil_fig_ext.canvas.manager.window.winfo_exists()
            if not alive: need_new = True
        except Exception:
            need_new = True
    if need_new:
        perfil_fig_ext, perfil_ax_ext = plt.subplots(figsize=(8.2, 4.6))
        try: perfil_fig_ext.canvas.manager.set_window_title("Perfil de Intensidad – CT")
        except Exception: pass
        perfil_ax_ext.set_title('Perfil de Intensidad')
        perfil_ax_ext.set_xlabel('Posición a lo largo de la línea')
        perfil_ax_ext.set_ylabel('UH')
        perfil_ax_ext.grid(True)
        perfil_fig_ext.tight_layout()
        perfil_fig_ext.show(block=False)

def ct_conectar_evento_click():
    def on_click(event):
        global ct_line_start, ct_line_end
        if event.inaxes != ct_ax: return
        if ct_line_start is None:
            ct_line_start = (event.xdata, event.ydata)
        else:
            ct_line_end = (event.xdata, event.ydata)
            ct_ax.plot([ct_line_start[0], ct_line_end[0]],
                       [ct_line_start[1], ct_line_end[1]],
                       color='lime', linewidth=2)
            if ct_ds is not None and 'PixelSpacing' in ct_ds:
                ps = ct_ds.PixelSpacing
                dx = (ct_line_end[0] - ct_line_start[0]) * float(ps[1])
                dy = (ct_line_end[1] - ct_line_start[1]) * float(ps[0])
                dist_mm = np.hypot(dx, dy)
                cx = (ct_line_start[0] + ct_line_end[0]) / 2
                cy = (ct_line_start[1] + ct_line_end[1]) / 2
                ct_ax.text(cx, cy, f'{dist_mm:.2f} mm', color='lime',
                           ha='center', va='bottom', fontsize=10,
                           bbox=dict(facecolor='black', alpha=0.4, edgecolor='none'))
            ct_fig_agg.draw()
            if show_perfil and (ct_line_start is not None) and (ct_line_end is not None):
                actualizar_perfil_externo()
            ct_line_start, ct_line_end = None, None
    if ct_fig is not None:
        ct_fig.canvas.mpl_connect('button_press_event', on_click)

def ct_mostrar_imagen(window):
    global ct_ds, ct_arr
    if not ct_archivos:
        sg.popup('Primero carga un rango CT.'); return
    archivo = ct_archivos[ct_idx]
    ct_ds = pydicom.dcmread(archivo)
    arr = ct_ds.pixel_array.astype(np.float32)
    if 'RescaleSlope' in ct_ds and 'RescaleIntercept' in ct_ds:
        arr = arr * float(ct_ds.RescaleSlope) + float(ct_ds.RescaleIntercept)
    ct_arr = arr
    vmin = CT_WL - CT_WW / 2; vmax = CT_WL + CT_WW / 2
    ct_ax.clear()
    ct_ax.imshow(ct_arr, cmap='gray', vmin=vmin, vmax=vmax, interpolation='bicubic')
    ct_ax.set_title(f'Imagen {ct_idx+1}/{len(ct_archivos)}')
    ct_ax.axis('off'); ct_fig_agg.draw()

def actualizar_perfil_externo():
    if (ct_line_start is None) or (ct_line_end is None) or (ct_arr is None): return
    _ensure_external_profile_window()
    h, w = ct_arr.shape[:2]
    L = max(1, int(np.hypot(ct_line_end[0]-ct_line_start[0], ct_line_end[1]-ct_line_start[1])))
    x_vals = np.linspace(ct_line_start[0], ct_line_end[0], num=L)
    y_vals = np.linspace(ct_line_start[1], ct_line_end[1], num=L)
    intensidades = []
    for x, y in zip(x_vals, y_vals):
        xi = _clamp(int(round(x)), 0, w-1)
        yi = _clamp(int(round(y)), 0, h-1)
        intensidades.append(ct_arr[yi, xi])
    perfil_ax_ext.clear()
    perfil_ax_ext.plot(range(len(intensidades)), intensidades, label='Perfil de Intensidad')
    refs = {"Hueso": 1000, "Tejidos blandos": 40, "Agua": 0, "Aire": -1000}
    for lbl, v in refs.items():
        perfil_ax_ext.axhline(v, linestyle='--', alpha=0.8, color='gray')
        perfil_ax_ext.text(max(1, int(len(intensidades)*0.02)), v+20, f'{lbl}: {v} UH',
                           fontsize=9, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
    perfil_ax_ext.set_xlabel('Posición'); perfil_ax_ext.set_ylabel('UH'); perfil_ax_ext.set_title('Perfil de Intensidad')
    perfil_ax_ext.grid(True); perfil_ax_ext.legend(loc='best')
    perfil_fig_ext.tight_layout(); perfil_fig_ext.canvas.draw_idle()
    try: plt.pause(0.001)
    except Exception: pass

# ================= Analizar (PET) – canvas inferior =================
csv_fig = None; csv_axs = None; csv_fig_agg = None

def analizar_calcular_intensidad_y_area_mm2(archivo_dicom):
    ds = pydicom.dcmread(archivo_dicom)
    arr = ds.pixel_array
    rescale_slope = float(getattr(ds, 'RescaleSlope', 1.0))
    mask = np.logical_and(arr >= PET_TMIN, arr <= PET_TMAX).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0.0, 0.0
    largest = max(contours, key=cv2.contourArea)
    roi = np.zeros_like(arr, dtype=np.uint8)
    cv2.drawContours(roi, [largest], -1, 255, thickness=cv2.FILLED)
    intensidad_media = float(np.mean(arr[roi > 0]) * rescale_slope)
    area_pix = float(cv2.contourArea(largest))
    if 'PixelSpacing' in ds:
        ps = ds.PixelSpacing
        area_mm2 = area_pix * float(ps[0]) * float(ps[1])
    else:
        area_mm2 = area_pix
    return intensidad_media, area_mm2

def analizar_exportar_csv_con_tiempo(archivos_seleccion, tiempos_s, ruta_csv):
    _ensure_dir(os.path.dirname(ruta_csv))
    with open(ruta_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Numero de Imagen (sel)', 'Tiempo (s)', 'Intensidad Media (Bq/mL)', 'Area (mm^2)'])
        for i, (fpath, t_s) in enumerate(zip(archivos_seleccion, tiempos_s), start=1):
            inten, area = analizar_calcular_intensidad_y_area_mm2(fpath)
            w.writerow([i, t_s, inten, area])

def _leer_csv_con_tiempo(ruta_csv):
    tmins, intens, areas = [], [], []
    with open(ruta_csv, 'r') as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        cols = {name.strip().lower(): idx for idx, name in enumerate(header)}
        idx_t = cols.get('tiempo (s)', 1)
        idx_i = cols.get('intensidad media (bq/ml)', 2)
        idx_a = cols.get('area (mm^2)', 3)
        for r in reader:
            if not r: continue
            tmins.append(float(r[idx_t]) / 60.0)
            intens.append(float(r[idx_i]))
            areas.append(float(r[idx_a]))
    return tmins, intens, areas

def _embed_csv_canvas_if_needed(window):
    global csv_fig, csv_axs, csv_fig_agg
    if csv_fig_agg is not None: return
    canvas = window['-CSV-CANVAS-'].TKCanvas
    w = max(canvas.winfo_width(), 1200); h = max(canvas.winfo_height(), 520)
    csv_fig = plt.Figure(figsize=(w/100, h/100), dpi=100)
    ax1 = csv_fig.add_subplot(1, 2, 1); ax2 = csv_fig.add_subplot(1, 2, 2)
    csv_axs = (ax1, ax2)
    csv_fig.tight_layout()
    csv_fig_agg = FigureCanvasTkAgg(csv_fig, canvas)
    csv_fig_agg.draw(); csv_fig_agg.get_tk_widget().pack(side='top', fill='both', expand=1)

def _render_en_canvas(window, tiempos_min, intens, areas, ruta_png=None):
    global csv_fig, csv_axs, csv_fig_agg
    _embed_csv_canvas_if_needed(window)
    canvas = window['-CSV-CANVAS-'].TKCanvas
    w = max(canvas.winfo_width(), 1200); h = max(canvas.winfo_height(), 520)
    csv_fig.set_size_inches(w/100, h/100, forward=True)
    ax1, ax2 = csv_axs
    ax1.clear(); ax2.clear()
    ax1.plot(tiempos_min, intens, marker='o')
    ax1.set_title('TAC'); ax1.set_xlabel('Tiempo (min)'); ax1.set_ylabel('Concentración de Actividad Media (Bq/mL)')
    ax1.grid(True); ax1.margins(x=0.02)
    ax2.plot(tiempos_min, areas, color='r', marker='o')
    ax2.set_title('Área de la ROI'); ax2.set_xlabel('Tiempo (min)'); ax2.set_ylabel('Área (mm²)')
    ax2.grid(True); ax2.margins(x=0.02)
    csv_fig.tight_layout(); csv_fig_agg.draw()
    if ruta_png:
        _ensure_dir(os.path.dirname(ruta_png))
        csv_fig.savefig(ruta_png, dpi=140, bbox_inches='tight')

# ========== NUEVO: Guardar álbum PNG del rango PET ==========
ALBUM_DIR_FIJO = r"C:\Users\saull\Documentos\Datos_PPS"

def guardar_album_pet(pet_files, titulo_global=None, save_path=None):
    """
    Crea un álbum (mosaico) en un solo PNG con las imágenes del rango PET seleccionado,
    dibujando el contorno de la ROI detectada. Guarda en ALBUM_DIR_FIJO.
    """
    n = len(pet_files)
    if n == 0:
        raise ValueError("No hay imágenes PET cargadas en el rango seleccionado.")

    # Definir grilla casi cuadrada (máx 6 columnas para no saturar)
    cols = min(6, int(np.ceil(np.sqrt(n))))
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1 or cols == 1:
        axes = np.atleast_2d(axes)

    for i, fpath in enumerate(pet_files):
        r = i // cols
        c = i % cols
        ax = axes[r, c]
        ds = pydicom.dcmread(fpath)
        arr = ds.pixel_array

        colormap = plt.cm.rainbow
        norm = plt.Normalize(vmin=arr.min(), vmax=arr.max())
        ax.imshow(colormap(norm(arr)))

        largest_contour, _roi = _pet_encontrar_roi_largest(arr)
        if largest_contour is not None:
            ax.plot(largest_contour[:, 0, 0], largest_contour[:, 0, 1], color='r', linewidth=1.6)
        ax.set_axis_off()
        ax.set_title(f'#{i+1}', fontsize=9)

    # Ocultar ejes vacíos si los hay
    for j in range(n, rows * cols):
        r = j // cols; c = j % cols
        axes[r, c].axis('off')

    if titulo_global:
        fig.suptitle(titulo_global, fontsize=14)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()

    _ensure_dir(ALBUM_DIR_FIJO)
    if save_path is None:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(ALBUM_DIR_FIJO, f'album_PET_{ts}.png')

    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return save_path

# ====================== Ventana principal ======================
def main():
    global pet_archivos, pet_idx, pet_all_archivos, pet_sel_indices
    global ct_archivos, ct_idx
    global ct_fig, ct_ax, ct_fig_agg
    global show_perfil, current_pet_modalidad

    # --------- Pestaña PET (Contorno & Polar) ----------
    pet_controls_col = [
        [sg.Text('Modalidad PET:'),  # ### NUEVO (Modalidad)
         sg.Combo(['Reposo', 'Estrés'], default_value=current_pet_modalidad,
                  key='-PET-MOD-CTROL-', size=(10, 1), readonly=True, enable_events=True)],
        [sg.Text('Paciente (PET):', font=('Helvetica', 12))],
        [sg.Combo(list(rutas_pacientes_pet.keys()), key='-PET-PAC-', size=(18, 1), font=('Helvetica', 11))],
        [sg.Text('Rango de imágenes (PT)', font=('Helvetica', 12, 'bold'))],
        [sg.Text('Inicio:'), sg.Input(key='-PET-INI-', size=(6, 1)),
         sg.Text('Fin:'), sg.Input(key='-PET-FIN-', size=(6, 1))],
        [sg.Button('Cargar PET', key='-PET-CARGAR-')],
        [sg.Button('Mostrar Imagen', key='-PET-MOSTRAR-')],
        [sg.Button('Anterior', key='-PET-ANT-'), sg.Button('Siguiente', key='-PET-SIG-')],
        [sg.Button('Mostrar Mapa Polar', key='-PET-POLAR-')],
        [sg.Text('', key='-PET-LBL-', size=(22, 1))]
    ]
    pet_view_col = [[sg.Image(key='-PET-IMG-', size=(800, 600))]]
    pet_tab = sg.Tab('PET – Contorno & Polar', [
        [sg.Column(pet_controls_col, element_justification='left'), sg.VSeparator(), sg.Column(pet_view_col)]
    ])

    # --------- Pestaña Analizar (PET) ----------
    default_csv_dir = os.path.join(os.path.expanduser("~"), "Documentos", "Datos_PPS")
    anal_controls = [
        [sg.Text('Modalidad PET:'),  # ### NUEVO (Modalidad)
         sg.Combo(['Reposo', 'Estrés'], default_value=current_pet_modalidad,
                  key='-PET-MOD-ANAL-', size=(10, 1), readonly=True, enable_events=True)],
        [sg.Text('Carpeta CSV:'), sg.Input(default_text=default_csv_dir, key='-CSV-DIR-', expand_x=True),
         sg.FolderBrowse('Explorar', target='-CSV-DIR-')],
        [sg.Text('Nombre de archivo CSV (sin extensión):'),
         sg.Input(key='-CSV-NAME-', size=(30, 1))],
        [sg.Button('Analizar Rango PET → CSV + PNG (tiempo)', key='-CSV-ANALIZAR-')],
        [sg.Text('O bien seleccionar un CSV existente:')],
        [sg.Input(key='-CSV-PATH-IN-', expand_x=True),
         sg.FileBrowse('Elegir CSV', target='-CSV-PATH-IN-', file_types=(("CSV", "*.csv"),))],
        [sg.Button('Graficar CSV (y guardar PNG)', key='-CSV-GRAFICAR-')],
        [sg.HSeparator()],
        # =======BOTÓN EN PESTAÑA CUANTIFICAR    =======
        [sg.Button('Guardar álbum PNG del rango PET', key='-PET-ALBUM-', button_color=('white', '#007ACC'))]
    ]
    anal_canvas_row = [[sg.Canvas(key='-CSV-CANVAS-', size=(1450, 520), expand_x=True, expand_y=True)]]
    anal_tab = sg.Tab('PET – Cuantificar', [
        [sg.Column(anal_controls, expand_x=True)],
        [sg.Column(anal_canvas_row, expand_x=True, expand_y=True)]
    ])

    # --------- Pestaña CT (Perfil) ----------
    ct_controls_col = [
        [sg.Text('Paciente (CT):', font=('Helvetica', 12))],
        [sg.Combo(list(rutas_pacientes_ct.keys()), key='-CT-PAC-', size=(18, 1), font=('Helvetica', 11))],
        [sg.Text('Rango de imágenes (CT)', font=('Helvetica', 12, 'bold'))],
        [sg.Text('Inicio:'), sg.Input(key='-CT-INI-', size=(6, 1)),
         sg.Text('Fin:'), sg.Input(key='-CT-FIN-', size=(6, 1))],
        [sg.Button('Cargar CT', key='-CT-CARGAR-')],
        [sg.Button('Mostrar CT', key='-CT-MOSTRAR-')],
        [sg.Button('Anterior', key='-CT-ANT-'), sg.Button('Siguiente', key='-CT-SIG-')],
        [sg.Checkbox('Mostrar perfil de intensidades (ventana externa)', key='-CT-PERFIL-', default=True)]
    ]
    ct_canvas_col = [[sg.Text('Imagen CT')],[sg.Canvas(key='-CT-CANVAS-', size=(740, 740))]]
    ct_tab = sg.Tab('CT – Perfil', [[sg.Column(ct_controls_col), sg.VSeparator(), sg.Column(ct_canvas_col)]])

    layout = [[sg.TabGroup([[pet_tab, anal_tab, ct_tab]], expand_x=True, expand_y=True)]]
    window = sg.Window('DICOM Suite (PET+CT) – Contorno/Polar/Análisis/Perfil',
                       layout, finalize=True, resizable=True, size=(1600, 950))

    # Figura CT embebida
    global ct_fig, ct_ax, ct_fig_agg
    ct_fig, ct_ax = plt.subplots(figsize=(7.4, 7.4))
    ct_fig_agg = embed_figure_in_canvas(ct_fig, window['-CT-CANVAS-'])
    ct_conectar_evento_click()

    # --------------------- loop ---------------------
    while True:
        event, values = window.read(timeout=50)
        if event in (sg.WIN_CLOSED, None): break

        # Sincroniza modalidaes entre pestañas  ### NUEVO (Modalidad)
        if event in ('-PET-MOD-CTROL-', '-PET-MOD-ANAL-'):
            sel = values.get(event) or 'Reposo'
            if sel not in ('Reposo', 'Estrés'):
                sel = 'Reposo'
            current_pet_modalidad = sel
            # Mantener ambas vistas sincronizadas
            try:
                if event == '-PET-MOD-CTROL-':
                    window['-PET-MOD-ANAL-'].update(value=current_pet_modalidad)
                else:
                    window['-PET-MOD-CTROL-'].update(value=current_pet_modalidad)
            except Exception:
                pass

        show_perfil = bool(values.get('-CT-PERFIL-', True))

        # ---------- PET ----------
        if event == '-PET-CARGAR-':
            pac = values.get('-PET-PAC-'); ini = parse_int(values.get('-PET-INI-')); fin = parse_int(values.get('-PET-FIN-'))
            if not pac or ini is None or fin is None or fin < ini:
                sg.popup('Selecciona paciente PET y rango válido (números).'); continue

            # Elegir base de rutas según modalidad  
            base_dict = rutas_pacientes_pet if current_pet_modalidad == 'Reposo' else rutas_pacientes_pet_estres
            base = base_dict.get(pac)

            if not base or not os.path.isdir(base): 
                sg.popup(f'Ruta PET no encontrada para {current_pet_modalidad}.'); 
                continue
            lista = [os.path.join(base, f) for f in sorted(os.listdir(base)) if f.startswith('PT')]
            if not lista: 
                sg.popup('No hay archivos PT* en la carpeta.'); 
                continue
            pet_all_archivos = lista[:]                   # todos
            pet_archivos = lista[ini:fin+1]               # selección
            pet_sel_indices = list(range(ini, fin+1))     # índices globales
            pet_idx = 0
            sg.popup(f'Se cargaron {len(pet_archivos)} imágenes PET (de {len(pet_all_archivos)} totales).\nModalidad: {current_pet_modalidad}')

        if event == '-PET-MOSTRAR-':
            if pet_archivos: pet_mostrar_imagen(window, pet_idx, len(pet_archivos))
            else: sg.popup('Carga primero un rango PET.')

        if event == '-PET-ANT-':
            if pet_archivos:
                pet_idx = (pet_idx - 1) % len(pet_archivos)
                pet_mostrar_imagen(window, pet_idx, len(pet_archivos))
            else: sg.popup('Carga primero un rango PET.')

        if event == '-PET-SIG-':
            if pet_archivos:
                pet_idx = (pet_idx + 1) % len(pet_archivos)
                pet_mostrar_imagen(window, pet_idx, len(pet_archivos))
            else: sg.popup('Carga primero un rango PET.')

        if event == '-PET-POLAR-':
            pet_mostrar_mapa_polar(window)

        # ---------- CT ----------
        if event == '-CT-CARGAR-':
            pac = values.get('-CT-PAC-'); ini = parse_int(values.get('-CT-INI-')); fin = parse_int(values.get('-CT-FIN-'))
            if not pac or ini is None or fin is None or fin < ini:
                sg.popup('Selecciona paciente CT y rango válido (números).'); continue
            base = rutas_pacientes_ct.get(pac)
            if not base or not os.path.isdir(base): sg.popup('Ruta CT no encontrada.'); continue
            lista = [os.path.join(base, f) for f in sorted(os.listdir(base)) if f.startswith('CT')]
            if not lista: sg.popup('No hay archivos CT* en la carpeta.'); continue
            ct_archivos = lista[ini:fin+1]; ct_idx = 0
            sg.popup(f'Se cargaron {len(ct_archivos)} imágenes CT.')

        if event == '-CT-MOSTRAR-':
            ct_mostrar_imagen(window)

        if event == '-CT-ANT-':
            if ct_archivos: ct_idx = max(0, ct_idx - 1); ct_mostrar_imagen(window)

        if event == '-CT-SIG-':
            if ct_archivos: ct_idx = min(len(ct_archivos) - 1, ct_idx + 1); ct_mostrar_imagen(window)

        # ---------- Analizar (PET) ----------
        if event == '-CSV-ANALIZAR-':
            if not pet_archivos or not pet_all_archivos or not pet_sel_indices:
                sg.popup('Primero carga un rango PET en la pestaña "PET – Contorno & Polar".'); continue

            # Calcula tiempos con la lógica nueva (AFD/NumberOfSlices si estático)
            tiempos_sel_s, tpc, dur_total, metodo = compute_time_grid_seconds(pet_all_archivos, pet_sel_indices)

            csv_dir = (values.get('-CSV-DIR-') or default_csv_dir).strip()
            csv_name = (values.get('-CSV-NAME-') or '').strip()
            if not csv_name:
                sg.popup('Escribe un nombre de archivo CSV.'); continue
            ruta_csv = os.path.join(csv_dir, f'{csv_name}.csv')
            ruta_png = os.path.join(csv_dir, f'{csv_name}_graficas.png')

            try:
                analizar_exportar_csv_con_tiempo(pet_archivos, tiempos_sel_s, ruta_csv)
                tmins, intens, areas = _leer_csv_con_tiempo(ruta_csv)
                _render_en_canvas(window, tmins, intens, areas, ruta_png=ruta_png)
                sg.popup(
                    f'Listo.\nModalidad: {current_pet_modalidad}\n'
                    f'Método tiempo: {metodo}\nTiempo por corte: {tpc:.3f} s\nDuración total estimada: {dur_total:.3f} s\n\n'
                    f'CSV: {ruta_csv}\nPNG: {ruta_png}'
                )
            except Exception as e:
                sg.popup_error(f'Error al analizar/guardar:\n{e}')

        if event == '-CSV-GRAFICAR-':
            ruta_csv = (values.get('-CSV-PATH-IN-') or '').strip()
            if not ruta_csv:
                csv_dir = (values.get('-CSV-DIR-') or default_csv_dir).strip()
                csv_name = (values.get('-CSV-NAME-') or '').strip()
                if csv_name: ruta_csv = os.path.join(csv_dir, f'{csv_name}.csv')
            if not ruta_csv:
                sg.popup('Selecciona un CSV (o escribe nombre y carpeta).'); continue
            ruta_png = os.path.splitext(ruta_csv)[0] + "_graficas.png"
            try:
                tmins, intens, areas = _leer_csv_con_tiempo(ruta_csv)
                _render_en_canvas(window, tmins, intens, areas, ruta_png=ruta_png)
                sg.popup(f'PNG guardado en: {ruta_png}')
            except Exception as e:
                sg.popup_error(f'Error al graficar CSV:\n{e}')

        # ======= Guardar el álbum desde la pestaña Analizar =======
        if event == '-PET-ALBUM-':
            try:
                if not pet_archivos:
                    sg.popup('Primero carga un rango PET en la pestaña "PET – Contorno & Polar".')
                    continue
                pac = values.get('-PET-PAC-') or 'Paciente'
                titulo = f'Álbum PET – {pac} ({current_pet_modalidad}) – rango seleccionado'
                # Nombre de archivo con rango si está disponible
                nombre = None
                if pet_sel_indices:
                    nombre = f"album_PET_{current_pet_modalidad}_{pac}_{pet_sel_indices[0]}-{pet_sel_indices[-1]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                save_path = os.path.join(ALBUM_DIR_FIJO, nombre) if nombre else None
                out_path = guardar_album_pet(pet_archivos, titulo_global=titulo, save_path=save_path)
                sg.popup(f'Álbum guardado en:\n{out_path}')
            except Exception as e:
                sg.popup_error(f'Error al guardar el álbum PNG:\n{e}')

    window.close()

if __name__ == "__main__":
    main()
