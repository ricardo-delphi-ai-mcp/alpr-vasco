# VASCO — dashboard de reconhecimento de placas

Interface web local para detecção e leitura de placas (ALPR/ANPR) **ao vivo e em lote**:
webcam, links do YouTube, RTSP/HLS, arquivos de vídeo e imagens, com histórico, lista de acesso,
estatísticas e exportação CSV.

O motor é o [fast-alpr](https://github.com/ankandrew/fast-alpr) (YOLOv9-t para detectar a placa +
CCT OCR para ler os caracteres), rodando em ONNX Runtime com **GPU NVIDIA (CUDA)** quando
disponível e fallback automático para CPU. Tudo fica na sua máquina: nenhuma imagem sai para a
nuvem.

## Funcionalidades

- **Ao vivo** — webcam, URL (YouTube/RTSP/HLS) ou arquivo em loop, com caixas desenhadas,
  FPS, placas na cena e cada leitura entrando no histórico no mesmo instante.
- **Contagem de pessoas** — detector RF-DETR (COCO) conta pessoas na cena e na sessão, com caixas
  no vídeo; pode ser desligado antes de iniciar.
- **Estimativa de homens/mulheres** — detecção facial YuNet + FairFace, com votos por trajetória
  para reduzir oscilações. É uma **estimativa**, não identificação biométrica.
- **Modo foco** — ao iniciar a transmissão, o dashboard mostra apenas o vídeo e as leituras
  desta sessão, com os checks **Placas** e **Pessoas** para ligar/desligar cada reconhecimento em
  tempo real. Um campo de URL permite trocar a fonte sem sair do foco: vazio usa o vídeo local
  pré-configurado; com um link, **Aplicar** muda para a URL. O botão “Modo completo” traz os
  controles de volta.
- **Vídeo do YouTube** — cole a URL, o `yt-dlp` baixa e o pipeline analisa quadro a quadro.
  Transmissões ao vivo (como as câmeras da orla do Rio) conectam direto, sem baixar.
- **Câmeras da orla do Rio** — atalhos para transmissões públicas de Copacabana (Posto 3,
  Posto 6 e panorama) no painel **URL / YouTube**.
- **Upload de imagem** — leitura imediata com imagem anotada e recorte da placa.
- **Upload de vídeo** — processamento em background com barra de progresso e cancelamento.
- **Dashboard** — totais, placas únicas, confiança média, fluxo por hora, distribuição de qualidade,
  placas frequentes e últimas detecções.
- **Histórico** — busca por placa, filtro por processamento, filtro “só autorizadas”, paginação e CSV.
- **Máscara da placa** — placas antigas aparecem como `ABC-1234` e Mercosul como `ABC1D23`.
  O banco e a busca continuam usando o texto normalizado (sem separador), então tanto faz digitar
  com ou sem hífen.
- **Lista de acesso** — cadastro de placas autorizadas; o status aparece em todo o histórico.
- **Detalhe da detecção** — imagem de evidência, confiança, votos, tempo no vídeo, observações,
  autorizar/remover e excluir.
- **Deduplicação temporal** — a mesma placa vista em quadros consecutivos vira uma única passagem,
  com votos e a melhor imagem escolhida.

## Como rodar

Pré-requisitos: Windows, [uv](https://docs.astral.sh/uv/) e conexão para baixar os modelos na
primeira execução (~11 MB).

```powershell
cd C:\Users\Ryakko\alpr
.\run.ps1
```

O script cria o `.venv` com Python 3.12, instala as dependências, abre
<http://127.0.0.1:8000> e sobe o servidor. Na primeira execução, os modelos de placa (~11 MB) e de
pessoas (~200 MB, incluindo o RF-DETR) são baixados para o cache local. Para antecipar os modelos
de pessoas/gênero:

```powershell
.\.venv\Scripts\python.exe scripts\download_people_models.py
```

Manual:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## GPU (CUDA)

O `requirements.txt` já instala o `onnxruntime-gpu` com as bibliotecas CUDA/cuDNN empacotadas
pelo pip (~1 GB de download). Requisitos:

- GPU NVIDIA compatível com CUDA 13 (a RTX 3060 funciona).
- Driver NVIDIA atualizado (o driver 580 ou superior já cobre CUDA 13).
- Windows x64 e Python 3.12.

Não é preciso instalar o CUDA Toolkit nem o cuDNN separadamente: o `app/gpu.py` registra as DLLs
que vêm em `site-packages/nvidia` antes de criar as sessões. Se a GPU não estiver disponível, o
sistema continua no CPU sem mudar nada.

Para conferir o dispositivo em uso:

```powershell
# no dashboard: deve mostrar "device": "GPU (CUDA)"
curl http://127.0.0.1:8000/api/health

# benchmark rápido de ALPR, pessoas e gênero
.\.venv\Scripts\python.exe scripts\bench_gpu.py
```

Em uma RTX 3060, o benchmark de referência fica em torno de 17 ms por frame no ALPR e 16 ms no
detector de pessoas, com a GPU em ~60% e menos de 1 GB de VRAM no modo ao vivo.

## Acesso externo (Cloudflare Tunnel)

O dashboard pode ser publicado sem abrir portas no roteador, usando um túnel da Cloudflare:

- URL pública: <https://cameras.karatepro.com.br>
- Túnel: `alpr-vasco` (ID `ef9c1e15-893e-471c-8f29-99acf27ac46b`)
- Configuração: `C:\Users\Ryakko\.cloudflared\config.yml`
- Inicialização automática: `start-vasco.ps1` + atalho `VASCO.vbs` na pasta Startup do Windows

O túnel encaminha `cameras.karatepro.com.br` para `http://127.0.0.1:8000` e sobe junto com o
Windows, junto com o servidor. Para recriar em outra máquina:

```powershell
cloudflared tunnel login
cloudflared tunnel create alpr-vasco
cloudflared tunnel route dns alpr-vasco cameras.karatepro.com.br
cloudflared tunnel run alpr-vasco
```

> **Atenção:** a URL é pública e não tem login. Qualquer pessoa com o link vê o vídeo e as
> leituras. Para proteger, ative o **Cloudflare Access** (Zero Trust → Access → Applications)
> com regra por e-mail, ou adicione autenticação na aplicação antes de usar em produção.

## Como usar

1. **Ao vivo**: escolha a fonte (webcam, URL/YouTube ou vídeo do projeto), ajuste o intervalo de
   análise e a confiança mínima. Marque **Contar pessoas** e/ou **Estimar homens/mulheres** se
   quiser as estatísticas demográficas e clique em **Iniciar transmissão**. Ao começar, o modo foco
   exibe o vídeo com as caixas e a tabela **Leituras desta sessão**, além dos checks **Placas** e
   **Pessoas** para ligar/desligar cada reconhecimento sem parar o vídeo; use **Modo completo** para
   trocar a fonte ou encerrar. No modo foco, o campo de URL troca a fonte na hora: deixe vazio e
   clique em **Aplicar** para voltar ao vídeo local (o último usado, ou `teste2.mp4`); cole um link
   e clique em **Aplicar** para transmitir a URL. Em **URL / YouTube**, o seletor
   **Câmeras da orla do Rio** preenche a URL de uma transmissão pública de Copacabana.
2. **Processar → Vídeo do YouTube**: cole o link, escolha o intervalo entre quadros
   (1 s é um bom equilíbrio) e a duração máxima. Use conteúdo próprio ou com autorização.
3. **Processar → Enviar arquivo**: arraste uma foto para leitura imediata ou um vídeo para a fila.
4. Acompanhe o progresso na mesma tela. Ao concluir, as placas aparecem em **Detecções**.
5. Cadastre veículos conhecidos em **Lista de acesso** e use o filtro “Só autorizadas”.
6. Exporte o histórico em CSV pelo botão no topo da tabela de detecções.

## Arquitetura

```
navegador (HTML/CSS/JS puro)
        │  REST + polling + MJPEG
        ▼
FastAPI  ──►  fila de jobs (thread)  ──►  fast-alpr (YOLOv9 + CCT OCR, ONNX)
   │                    │
   │                    ▼
   │              crops / snapshots / vídeos
   └──────────►  sessão ao vivo (thread)  ──►  fast-alpr + OpenCV
                        │
                        ▼
                     SQLite (detecções em tempo real)
```

- `app/main.py` — API REST, estatísticas, CSV, arquivos estáticos.
- `app/jobs.py` — download do YouTube, amostragem de quadros, deduplicação e gravação das evidências.
- `app/live.py` — captura contínua (webcam/URL/arquivo), tracking, streaming MJPEG e gravação imediata.
- `app/engine.py` — wrapper thread-safe do fast-alpr.
- `app/people.py` — detector de pessoas (RF-DETR) e estimativa de gênero por rosto (YuNet + FairFace).
- `app/plates.py` — normalização e correção de caracteres ambíguos para os formatos brasileiros.
- `app/static/` — dashboard (sem frameworks, sem CDN).
- `data/alpr.db` — SQLite; `data/media/` — recortes, snapshots e imagens anotadas.

### API principal

| Método | Rota | Descrição |
|---|---|---|
| GET | `/api/stats` | cards, gráficos e últimas detecções |
| GET | `/api/detections` | histórico com filtros e paginação |
| GET | `/api/detections/export.csv` | exportação CSV |
| PATCH | `/api/detections/{id}` | observação / revisão |
| DELETE | `/api/detections/{id}` | excluir detecção |
| GET | `/api/jobs` | processamentos e progresso |
| POST | `/api/jobs/youtube` | enfileirar vídeo do YouTube |
| POST | `/api/jobs/upload` | imagem (síncrono) ou vídeo (fila) |
| POST | `/api/jobs/{id}/cancel` | cancelar (também encerra a sessão ao vivo) |
| DELETE | `/api/jobs/{id}` | remover processamento e detecções |
| GET/POST/DELETE | `/api/allowlist` | lista de acesso |
| POST | `/api/live/start` | iniciar transmissão (`webcam`, `url` ou `file`) |
| POST | `/api/live/stop` | encerrar transmissão |
| POST | `/api/live/options` | ligar/desligar placas, pessoas e gênero durante a transmissão |
| GET | `/api/live/status` | FPS, frames, placas ativas, pessoas (agora/sessão/homens/mulheres) e estado |
| GET | `/api/live/stream` | stream MJPEG adaptativo (`w`, `q`, `fps`) com as caixas desenhadas |
| GET | `/api/live/frame` | um JPEG do último quadro (modo Eco/snapshot) |
| GET | `/api/live/cameras` | webcams disponíveis |
| GET | `/api/live/videos` | vídeos disponíveis no projeto |

## Ajustes rápidos

| O quê | Onde |
|---|---|
| Confiança mínima | `MIN_CONF` em `app/engine.py` (padrão `0.45`) |
| Intervalo de inferência ao vivo | `interval` enviado em `/api/live/start` (padrão `0.2 s`) |
| Janela de deduplicação ao vivo | `LIVE_GAP` em `app/live.py` (padrão `6 s`) |
| Tempo “na cena” | `ACTIVE_WINDOW` em `app/live.py` (padrão `4 s`) |
| Intervalo do detector de pessoas | `PEOPLE_INTERVAL` em `app/live.py` (padrão `1 s`) |
| Intervalo da estimativa de gênero | `GENDER_INTERVAL` em `app/live.py` (padrão `1,5 s`) |
| Confiança do detector de pessoas | `PERSON_CONF` em `app/people.py` (padrão `0.35`) |
| Confiança do rosto | `FACE_CONF` em `app/people.py` (padrão `0.6`) |
| Largura máxima do vídeo | `MAX_WIDTH` em `app/live.py` (padrão `1024 px`) |
| Janela de deduplicação do lote | `TRACK_GAP` em `app/jobs.py` (padrão `4 s`) |
| Tamanho máximo de upload | `MAX_IMAGE` / `MAX_VIDEO` em `app/main.py` |
| Porta do servidor | `run.ps1` e `app/main.py` |
| Resolução de análise | limite de 1280 px de largura em `app/jobs.py` |

## Limitações e acurácia

- O modelo é global (65+ países) e funciona bem com placas Mercosul e antigas, mas **não foi
  treinado especificamente com o dataset brasileiro**. Para produção, vale fine-tuning com
  [RodoSol-ALPR](https://github.com/rodosol-alpr) ou UFPR-ALPR.
- Placas distantes, tremidas, escuras ou em ângulo continuam sendo o gargalo — a interface não
  resolve isso; a câmera e a iluminação resolvem.
- O OCR pode confundir `0/O`, `1/I`, `5/S`, `8/B`. O projeto corrige apenas quando a troca gera
  um formato brasileiro válido e com **no máximo uma** substituição.
- Votos e confiança ajudam a separar leitura boa de leitura duvidosa; use o filtro de qualidade.
- No modo ao vivo, a inferência roda a cada 0,2 s por padrão. Com GPU, o FPS do vídeo se mantém
  estável e a leitura acompanha a cena; no CPU, a taxa de leitura depende da cena e da distância
  das placas. Webcam usa DirectShow no Windows; se a câmera não aparecer, use uma URL ou um arquivo.
- Vídeos do YouTube são baixados antes de começar; transmissões ao vivo conectam direto. Para
  transmissões realmente ao vivo, use a URL direta do stream (HLS) quando disponível.
- **Câmeras da orla**: são transmissões públicas de terceiros no YouTube; disponibilidade,
  enquadramento e qualidade dependem do canal. Pessoas distantes ou pequenas podem não ser contadas.
- **Contagem de pessoas**: usa RF-DETR nano; funciona melhor com pessoas de corpo inteiro e boa
  iluminação. Multidões muito sobrepostas podem ser subcontadas.
- **Homens/mulheres**: é uma estimativa a partir do rosto (FairFace). Não funciona com rosto
  coberto, de costas, muito pequeno ou em ângulo; pessoas sem rosto visível entram como “sem
  classificação”. Não use para decisões automatizadas, controle de acesso ou perfilamento.

## Privacidade e LGPD

Placa de veículo é dado pessoal. Este projeto foi feito para rodar **offline**, mas o histórico
com imagens continua sendo tratamento de dados: defina base legal, prazo de retenção e controle
de acesso antes de usar em produção. Para um cenário mais restritivo, hasheie a placa e descarte
os recortes após a conferência.

A contagem de pessoas e a estimativa de homens/mulheres também envolvem dados pessoais (e gênero é
dado sensível na LGPD). Use apenas com base legal, informe as pessoas quando aplicável e não tome
decisões automatizadas com base na estimativa. O dashboard público não tem login; proteja o acesso
com Cloudflare Access ou autenticação própria.

## Próximos passos sugeridos

- **Múltiplas câmeras** — uma sessão ao vivo por fonte, com grade de monitoramento.
- **Gravação de clipes** — salvar alguns segundos antes/depois de cada placa lida.
- **Otimização de GPU** — batching e FP16/TensorRT para muitas câmeras simultâneas.
- **Autenticação** — login simples e proteção das rotas antes de expor na rede.
- **Postgres** — trocar o SQLite se houver múltiplas câmeras/usuários.
- **Fine-tuning** — treinar detector/OCR com RodoSol-ALPR e validar por faixa de confiança.
- **Webhooks** — disparar ação ao detectar placa autorizada (portão, notificação).

## Licença

O código deste dashboard é de uso livre no seu projeto. O `fast-alpr` e o modelo YOLOv9 são
distribuídos sob **AGPL-3.0**; revise a licença antes de uso comercial. O download de vídeos do
YouTube deve respeitar os termos da plataforma e os direitos do conteúdo.

Modelos de pessoas/gênero: **RF-DETR** (Roboflow, Apache-2.0), **YuNet** (OpenCV Zoo, MIT) e
**FairFace** (Karkkainen & Joo, WACV 2021; pesos CC BY 4.0, via `dchen236/FairFace`). A atribuição
ao FairFace deve ser mantida ao redistribuir o projeto.
