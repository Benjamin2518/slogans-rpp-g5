# Publicar la web en Render (gratis)

## 1. Código en GitHub
El repositorio `slogans-rpp-g5` contiene esta carpeta `deploy/`. Si cambias el modelo
o la página, vuelve a ejecutar `.venv\Scripts\python.exe src\make_deploy.py`, haz
commit y push. Render se vuelve a desplegar solo.

## 2. Crear el servicio en Render
1. Entra a https://render.com y elige **Sign in with GitHub**. El plan gratis no pide tarjeta.
2. Ve a **New +** → **Web Service** → **Git Provider**. Autoriza a Render a ver
   el repositorio `slogans-rpp-g5` y selecciónalo.
3. Completa el formulario:
   - Name: `slogans-rpp-g5` (define la URL).
   - Language / Runtime: **Docker**, que detecta el Dockerfile solo.
   - Region: **Oregon** o **Virginia** (cualquiera sirve).
   - Instance Type: **Free**.
   - En *Advanced*, pon Health Check Path: `/health`.
4. Pulsa **Deploy Web Service**. El primer build tarda unos 5 a 10 minutos. Cuando el log diga
   `Uvicorn running on http://0.0.0.0:10000` y el estado sea **Live**, la URL ya funciona:
   `https://slogans-rpp-g5.onrender.com`. Esa va en el paper y se envía al profesor.

## 3. Mantenerlo despierto (UptimeRobot)
El plan gratis de Render apaga el servicio tras 15 minutos sin visitas, y al apagarse
deja de escuchar la radio. Para que siga activo:
1. Crea una cuenta gratis en https://uptimerobot.com.
2. Ve a **Add New Monitor**:
   - Tipo: **HTTP(s)**.
   - URL: `https://slogans-rpp-g5.onrender.com/health`.
   - Intervalo: **5 minutos**.
3. Guarda. Las 750 horas gratis al mes de Render alcanzan para tenerlo encendido todo el mes.

## Notas
- El historial (apariciones y clips) se guarda en `/tmp` del servidor y se borra en
  cada nuevo despliegue o reinicio. Por eso conviene no tocarlo los días de revisión.
- Si el log de Render muestra "Out of memory", avísame: se puede quitar el
  guardado de clips o bajar la memoria de la ventana.
