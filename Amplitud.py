"""
Sistema de Modulación en Amplitud (AM)
Actividad Formativa 4 - Implementación y análisis
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftshift, fftfreq

# ============================================================================
# DEFINICIÓN DE LA SEÑAL DE ENTRADA (INFORMACIÓN)
# ============================================================================

# Parámetros de simulación
fs = 10000  # Frecuencia de muestreo (Hz)
T = 1       # Duración de la señal (segundos)
t = np.linspace(0, T, int(fs * T), endpoint=False)

# Señal de información (baja frecuencia) - mensaje
fm = 50      # Frecuencia de la señal moduladora (Hz)
Am = 1       # Amplitud de la señal moduladora
mensaje = Am * np.cos(2 * np.pi * fm * t)

# Señal portadora (alta frecuencia)
fc = 1000    # Frecuencia de la portadora (Hz)
Ac = 1       # Amplitud de la portadora
portadora = Ac * np.cos(2 * np.pi * fc * t)

# ============================================================================
# IMPLEMENTACIÓN DE LA MODULACIÓN AM
# ============================================================================

# Índice de modulación (m)
m = 0.8  # 0 < m <= 1 para evitar sobremodulación

# Señal modulada AM: s(t) = Ac [1 + m * m(t)] * cos(2πfc t)
senal_am = Ac * (1 + m * mensaje) * np.cos(2 * np.pi * fc * t)

# ============================================================================
# VISUALIZACIÓN EN DOMINIO DEL TIEMPO Y FRECUENCIA
# ============================================================================

# Función para calcular FFT
def calcular_fft(senal, fs):
    N = len(senal)
    f = fftfreq(N, 1/fs)
    espectro = fftshift(fft(senal))
    magnitud = np.abs(espectro) / N
    return f, magnitud

# Gráficas
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Señal mensaje (dominio tiempo)
axes[0, 0].plot(t[:500], mensaje[:500], 'b', linewidth=1.5)
axes[0, 0].set_xlabel('Tiempo (s)')
axes[0, 0].set_ylabel('Amplitud')
axes[0, 0].set_title('Señal de información (mensaje)')
axes[0, 0].grid(True, alpha=0.3)

# Señal modulada (dominio tiempo)
axes[0, 1].plot(t[:500], senal_am[:500], 'r', linewidth=1)
axes[0, 1].set_xlabel('Tiempo (s)')
axes[0, 1].set_ylabel('Amplitud')
axes[0, 1].set_title('Señal modulada AM (dominio tiempo)')
axes[0, 1].grid(True, alpha=0.3)

# Espectro de la señal modulada
f, magnitud = calcular_fft(senal_am, fs)
axes[1, 0].plot(f, magnitud, 'g', linewidth=1)
axes[1, 0].set_xlim([-1500, 1500])
axes[1, 0].set_xlabel('Frecuencia (Hz)')
axes[1, 0].set_ylabel('Magnitud')
axes[1, 0].set_title('Espectro de la señal AM')
axes[1, 0].grid(True, alpha=0.3)

# Espectro de la señal modulada (zoom banda lateral)
axes[1, 1].plot(f, magnitud, 'purple', linewidth=1)
axes[1, 1].set_xlim([800, 1200])
axes[1, 1].set_xlabel('Frecuencia (Hz)')
axes[1, 1].set_ylabel('Magnitud')
axes[1, 1].set_title('Espectro AM - Zoom (banda lateral)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# ANÁLISIS DE RUIDO Y DISTORSIÓN
# ============================================================================

print("\n" + "="*60)
print("ANÁLISIS DE RUIDO, DISTORSIÓN Y ATENUACIÓN")
print("="*60)

# 4.1 Introducción de ruido AWGN (Ruido Blanco Gaussiano)
def agregar_ruido(senal, snr_db):
    """Agrega ruido AWGN a la señal con una relación señal-ruido dada"""
    potencia_senal = np.mean(senal**2)
    snr_linear = 10**(snr_db/10)
    potencia_ruido = potencia_senal / snr_linear
    ruido = np.sqrt(potencia_ruido) * np.random.randn(len(senal))
    return senal + ruido, ruido

# Diferentes niveles de SNR
snr_valores = [20, 10, 5]  # dB

fig_ruido, axes_ruido = plt.subplots(2, 3, figsize=(15, 8))
fig_ruido.suptitle('Efecto del Ruido en Señal AM', fontsize=14, fontweight='bold')

for idx, snr_db in enumerate(snr_valores):
    senal_con_ruido, ruido = agregar_ruido(senal_am, snr_db)
    
    # Tiempo (zoom)
    axes_ruido[0, idx].plot(t[:500], senal_con_ruido[:500], 'orange', linewidth=0.8)
    axes_ruido[0, idx].set_xlabel('Tiempo (s)')
    axes_ruido[0, idx].set_ylabel('Amplitud')
    axes_ruido[0, idx].set_title(f'SNR = {snr_db} dB (Tiempo)')
    axes_ruido[0, idx].grid(True, alpha=0.3)
    
    # Frecuencia
    f_ruido, mag_ruido = calcular_fft(senal_con_ruido, fs)
    axes_ruido[1, idx].plot(f_ruido, mag_ruido, 'brown', linewidth=0.8)
    axes_ruido[1, idx].set_xlim([800, 1200])
    axes_ruido[1, idx].set_xlabel('Frecuencia (Hz)')
    axes_ruido[1, idx].set_ylabel('Magnitud')
    axes_ruido[1, idx].set_title(f'Espectro SNR = {snr_db} dB')
    axes_ruido[1, idx].grid(True, alpha=0.3)
    
    # Cálculo de distorsión
    error_cuadratico = np.mean((senal_am - senal_con_ruido)**2)
    print(f"SNR {snr_db} dB - Error cuadrático medio: {error_cuadratico:.6f}")

plt.tight_layout()
plt.show()

# ============================================================================
# ANÁLISIS DE ATENUACIÓN (PÉRDIDA DE SEÑAL)
# ============================================================================

atenuaciones = [0.2, 0.5, 0.8]  # Factor de atenuación (1 = sin pérdida)

fig_atenuacion, axes_aten = plt.subplots(1, 3, figsize=(15, 4))
fig_atenuacion.suptitle('Efecto de Atenuación en Señal AM', fontsize=14, fontweight='bold')

for idx, atenuacion in enumerate(atenuaciones):
    senal_atenuada = atenuacion * senal_am
    
    axes_aten[idx].plot(t[:500], senal_atenuada[:500], 'teal', linewidth=1)
    axes_aten[idx].set_xlabel('Tiempo (s)')
    axes_aten[idx].set_ylabel('Amplitud')
    axes_aten[idx].set_title(f'Atenuación = {atenuacion*100:.0f}%')
    axes_aten[idx].grid(True, alpha=0.3)
    
    print(f"Atenuación {atenuacion*100:.0f}% - Potencia señal: {np.mean(senal_atenuada**2):.6f}")

plt.tight_layout()
plt.show()

# ============================================================================
# ANÁLISIS DE DISTORSIÓN POR SOBREMODULACIÓN
# ============================================================================

indices_modulacion = [0.5, 1.0, 1.5]  # m <= 1 (correcto), m > 1 (sobremodulación)

fig_sobremod, axes_sobremod = plt.subplots(2, 3, figsize=(15, 8))
fig_sobremod.suptitle('Efecto del Índice de Modulación (Sobremodulación)', fontsize=14, fontweight='bold')

for idx, m_val in enumerate(indices_modulacion):
    senal_sobremod = Ac * (1 + m_val * mensaje) * np.cos(2 * np.pi * fc * t)
    
    # Tiempo
    axes_sobremod[0, idx].plot(t[:500], senal_sobremod[:500], 'darkred', linewidth=1)
    axes_sobremod[0, idx].set_xlabel('Tiempo (s)')
    axes_sobremod[0, idx].set_ylabel('Amplitud')
    axes_sobremod[0, idx].set_title(f'm = {m_val}')
    axes_sobremod[0, idx].grid(True, alpha=0.3)
    
    # Espectro
    f_sobremod, mag_sobremod = calcular_fft(senal_sobremod, fs)
    axes_sobremod[1, idx].plot(f_sobremod, mag_sobremod, 'darkgreen', linewidth=1)
    axes_sobremod[1, idx].set_xlim([800, 1200])
    axes_sobremod[1, idx].set_xlabel('Frecuencia (Hz)')
    axes_sobremod[1, idx].set_ylabel('Magnitud')
    axes_sobremod[1, idx].set_title(f'Espectro m = {m_val}')
    axes_sobremod[1, idx].grid(True, alpha=0.3)
    
    # Detectar sobremodulación
    if m_val > 1:
        print(f"⚠️ SOBREMODULACIÓN detectada (m = {m_val}): la envolvente no representa fielmente la señal")

plt.tight_layout()
plt.show()

# ============================================================================
# DEMODULACIÓN (Detección de envolvente)
# ============================================================================

# Demodulación usando detector de envolvente (rectificador + filtro paso bajo)
def demodular_am(senal_am_modulada, fc, fs):
    """Demodulación AM mediante detección de envolvente"""
    # Rectificación (valor absoluto)
    senal_rectificada = np.abs(senal_am_modulada)
    
    # Filtro paso bajo para extraer envolvente
    frecuencia_corte = 200  # Hz (mayor que fm)
    b, a = signal.butter(4, frecuencia_corte/(fs/2), btype='low')
    envolvente = signal.filtfilt(b, a, senal_rectificada)
    
    # Remover componente DC
    envolvente = envolvente - np.mean(envolvente)
    
    # Normalizar
    envolvente = envolvente / np.max(np.abs(envolvente))
    return envolvente

# Demodular señal original (sin ruido)
senal_demodulada = demodular_am(senal_am, fc, fs)

fig_demod, ax_demod = plt.subplots(1, 1, figsize=(12, 5))
ax_demod.plot(t[:500], mensaje[:500], 'b--', linewidth=1.5, label='Mensaje original')
ax_demod.plot(t[:500], senal_demodulada[:500], 'r', linewidth=1, label='Señal demodulada')
ax_demod.set_xlabel('Tiempo (s)')
ax_demod.set_ylabel('Amplitud')
ax_demod.set_title('Demodulación AM - Detección de envolvente')
ax_demod.legend()
ax_demod.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================================
# ANÁLISIS DE DESEMPEÑO
# ============================================================================

print("\n" + "="*60)
print("RESUMEN DE ANÁLISIS")
print("="*60)

print(f"\nConfiguración del sistema:")
print(f"  - Frecuencia de mensaje: {fm} Hz")
print(f"  - Frecuencia de portadora: {fc} Hz")
print(f"  - Índice de modulación: {m}")
print(f"  - Frecuencia de muestreo: {fs} Hz")

print(f"\nCaracterísticas espectrales:")
print(f"  - Portadora: {fc} Hz")
print(f"  - Banda lateral superior: {fc + fm} Hz")
print(f"  - Banda lateral inferior: {fc - fm} Hz")
print(f"  - Ancho de banda total: {2*fm} Hz")

print(f"\nObservaciones:")
print(f"  - Con m = {m}, la modulación es correcta (sin sobremodulación)")
print(f"  - El ruido AWGN afecta principalmente la calidad de demodulación")
print(f"  - La atenuación reduce la potencia sin distorsionar la forma de onda")
print(f"  - La sobremodulación (m > 1) causa inversión de fase y pérdida de información")