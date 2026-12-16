---
title: Slogans RPP en tiempo real (Grupo 5)
emoji: 📻
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Detección de slogans en RPP en tiempo real (Grupo 5)

Examen final de Analítica de Datos (FIIS). Lee el streaming de RPP
(https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio), lo corta en
ventanas de 2 s cada 1 s, extrae 76 características con librosa y las clasifica
con una red neuronal (MLP 50-128-11) en 10 slogans + OTROS.
