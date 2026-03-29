# Implementación y análisis de un sistema de modulación en amplitud (AM)

**Señal simulada:** * Mensaje: Senoidal de baja frecuencia (50 Hz)
*Portadora: Senoidal de alta frecuencia (1000 Hz)

**Modulación implementada:**
*Tipo: AM Convencional (Doble Banda Lateral con Portadora)
*Parámetro: Índice de modulación ajustable ($m$)

**Análisis realizado:**
*Dominio del tiempo: Visualización de la envolvente y señales portadora/mensaje.
*Dominio de la frecuencia: Análisis de bandas laterales mediante FFT.
*Simulación de canal: Impacto de ruido AWGN, atenuación de potencia y distorsión.
*Demodulación: Recuperación mediante detector de envolvente (Rectificador + Filtro Butter).