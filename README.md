# Tiro ao Pato com IA (versão rede neural)

Clone do projeto `~/tiro-ao-pato` em que a decisão de atirar deixa de ser uma regressão logística e passa a ser uma **rede neural no TensorFlow.js**, treinada durante o jogo. Não há treino de fábrica: a página começa do zero e a rede aprende a cada tiro.

A visão continua a do módulo 04 da pós ("Como vencer qualquer jogo", Erick Wendel): print do canvas, YOLOv5n no TensorFlow.js dentro de um Web Worker, caixas, centro, tiro.

## Como rodar

```bash
python3 -m http.server 8091 --bind 127.0.0.1 --directory ~/tiro-ao-pato-neural
```

Abra http://127.0.0.1:8091. A porta 8091 permite rodar ao lado da versão original (8090).

- **JOGAR**: você mira com o mouse e atira com `Espaço`.
- **DEIXAR A IA JOGAR**: a IA assume. A tecla `I` liga e desliga a IA no meio da partida.
- **zerar o aprendizado** (na tela inicial e no fim de jogo): apaga a rede salva neste navegador e cria uma nova, sem saber nada.
- **Painel de treino**: a tecla `T` mostra e esconde (ver abaixo).
- **MODO AUTOMÁTICO** (botão na tela inicial e no fim de jogo, ou tecla `A`): a IA começa uma partida nova sozinha 3 s depois do fim da anterior, e também ao abrir a página. A escolha fica salva no navegador. Desliga pelo mesmo botão, pela tecla `A`, ao apertar **JOGAR** ou ao desligar a IA com `I` no meio da partida. Se a IA estiver com erro, o modo se desliga sozinho para não ficar num ciclo de partidas perdidas.

O TensorFlow.js é baixado da CDN jsDelivr (na página e no Worker), então é preciso internet na primeira carga.

## Regras do jogo

- A cada rodada saem 2 patos (3 a partir do nível 3), com 1 tiro a mais que o número de patos.
- Cada pato que foge custa 1 vida; são 3 vidas.
- A cada 5 patos abatidos o nível sobe: patos mais rápidos, que mudam de direção com mais frequência e fogem mais cedo.

## Arquivos

| Arquivo | O que é |
|---|---|
| `index.html` | o jogo e a IA (rastreamento, decisão e treino da rede) |
| `ml/worker.js` | Web Worker com o YOLOv5n: recebe o print, devolve as caixas |
| `ml/yolov5n_web_model/` | modelo YOLOv5n do curso (COCO, 80 classes) |

## Como a IA funciona

| Etapa | O que faz | Aprende? |
|---|---|---|
| 1. Visão | YOLOv5n no Worker recebe o print do canvas e devolve caixas `kite`/`bird` | Não: pré-treinado no COCO, fixo |
| 2. Rastreamento | liga cada caixa ao mesmo pato do print anterior e estima a velocidade | Não: regras fixas |
| 3. Decisão | rede neural estima a chance de o tiro acertar | **Sim**, a cada tiro |

As etapas 1 e 2 são idênticas às da versão original (ver `~/tiro-ao-pato/README.md`): mira fora do print, velocidade por mínimos quadrados sobre 4 pontos, previsão com quique nas laterais, salto acima de 900 px/s tratado como outro pato.

### Entrada da rede: 8 atributos

Calculados em `featuresOf`, todos vindos só dos prints, nunca do estado interno do jogo:

| Atributo | Para que serve |
|---|---|
| `\|vx\|` | velocidade horizontal. Pato voando sempre anda de lado; pato abatido cai reto |
| `vy` | velocidade vertical (positivo = descendo) |
| `velocidade` | rapidez total |
| `rastro` | em quantos prints seguidos o pato foi visto |
| `confiança` | nota que o YOLO deu à caixa |
| `perto do abatido` | o quanto o alvo está perto (ou abaixo) de onde a IA acertou há pouco |
| `altura/largura` | formato da caixa. Pato girando enquanto cai fica com caixa mais quadrada |
| `curva` | o quanto os pontos do rastro fogem de uma reta (pato mudando de direção) |

### A rede

```
8 atributos -> Dense 16 (ReLU) -> Dense 8 (ReLU) -> Dense 1 (sigmoide) = chance de acerto
```

- Montada em `buildModel` com `tf.sequential`, otimizador Adam (taxa 0,01) e perda `binaryCrossentropy`.
- O viés da saída começa em 2: a rede nasce disposta a atirar em tudo (chance de cerca de 84-88%) e aprende o que dá errado. Sem isso, começaria em 50% e travaria a decisão.
- Roda no backend `cpu` da página: a rede é minúscula, e assim a GPU fica livre para o YOLO no Worker.
- Se a chance for 0,5 ou mais, a IA atira; senão, segura o tiro.

Diferente da regressão, que só soma pesos, as camadas escondidas permitem aprender combinações, como "descendo rápido **e** sem andar de lado **e** perto de onde acabou de acertar = pato abatido caindo".

### Como ela aprende

1. **Cada tiro vira um exemplo** (`learn`): os 8 atributos e o rótulo `1` (acertou) ou `0` (errou). O resultado vem do placar, a mesma informação que o jogador vê.
2. **Aprender quando não atira** (`learnFromEscapes`): se ela perde uma vida até 2,5 s depois de ter segurado tiros, cada pato em que ela segurou o tiro vira **um** exemplo (o mais recente daquele rastro) com rótulo suave `0,8` ("devia ter atirado", sem certeza de que acertaria). Patos perto de onde ela acabou de acertar ficam de fora: provavelmente eram abatidos caindo, e não atirar neles foi a decisão certa.
3. **Exploração**: em 8% dos casos duvidosos, quando sobra munição, ela atira mesmo assim para testar se estava errada.
4. **Memória de experiências**: os exemplos ficam numa lista de até 2.000 itens.
5. **Treino curto depois de cada tiro** (`trainStep`): um lote de até 64 exemplos, com os 16 mais novos e o resto sorteado da memória, por 2 épocas com `model.fit`. Sortear exemplos antigos evita que a rede esqueça o que aprendeu antes. Se chega exemplo novo enquanto treina, treina de novo ao terminar.

### Onde o aprendizado fica

- Depois de cada treino, `saveBrain` grava no `localStorage` (chave `tiro-ao-pato-neural.ia.rede.v1`) os pesos da rede (`getWeights`), os últimos 800 exemplos da memória, os contadores e os dados do painel (últimos 800 tiros, 300 passos de erro e 20 partidas). Ocupa algumas dezenas de KB (25 KB com cerca de 110 tiros).
- Ao abrir a página, `loadBrain` remonta a rede com `setWeights`. Recomeçar a partida ou recarregar não apaga nada.
- Sem nada salvo, ou depois de "zerar o aprendizado", a rede nasce do zero.

## Painel de treino

Fica no canto direito, por cima do jogo, mas fora do print que vai para o YOLO (é HTML, não está no canvas). A tecla `T` mostra e esconde, e a escolha fica salva. Em telas com menos de 900 px de largura ele começa escondido.

| Item | O que mostra |
|---|---|
| Fase | em qual das 4 fases a rede está, pelo total de tiros: Nascendo (até 30), Aprendendo o básico (até 150), Refinando (até 500) e Madura. A barra mostra quanto falta para a próxima |
| Agora | se está treinando, quantos passos de treino já fez e quantos exemplos tem na memória |
| Pontaria acumulada | acertos sobre tiros, somando todas as partidas |
| Últimos 50 tiros | pontaria recente, com ▲ ou ▼ em relação à acumulada |
| Nesta partida | acertos, tiros e tiros segurados da partida atual |
| Acurácia da rede | nos tiros guardados na memória, quantas vezes a rede acerta a previsão "vai acertar / vai errar" (limiar de 50%). Ao lado, a chance média que ela previu nos últimos tiros, para comparar com a pontaria real |
| Curva de pontaria | média móvel dos últimos 20 tiros, tiro a tiro. A linha de 50% é a referência |
| Curva de erro | erro (`binaryCrossentropy`) a cada passo de treino. Menor é melhor |
| Últimas partidas | nível, patos abatidos, tiros e pontaria das 5 últimas partidas da IA |
| Rodapé | tiros de exploração e exemplos de "devia ter atirado" |

Passando o mouse nas curvas, aparece o valor de cada ponto.

## Resultados

Partindo do zero, num Chromium automatizado (cerca de 60 ms por print), 5 partidas de 45 s:

| Partida | Pontaria | Nível | Vidas no fim | Erro do treino |
|---|---|---|---|---|
| 1 | 71% | 4 | 0 (morreu aos 18 s) | 0,44 |
| 2 | 94% | 11 | 2 | 0,50 |
| 3 | 80% | 10 | 1 | 0,30 |
| 4 | 89% | 10 | 1 | 0,28 |
| 5 | 82% | 9 | 0 | 0,40 |

Comparação com a regressão logística da versão original, também do zero: lá foram 87-94% e nível 11-12 em todas as partidas. Com tão poucos exemplos (cerca de 250 tiros), a rede ainda oscila mais e segura mais tiros. Ela tende a passar a regressão com mais partidas, quando a memória cresce o bastante para as combinações aparecerem.

## Limitações

- **Aprende a escolher o alvo, não a mirar melhor.** O ponto da mira é uma conta fixa; os tiros que raspam o pato vêm dela.
- **Precisa de mais experiência que a regressão** para se estabilizar.
- **O YOLO não foi retreinado com o desenho do pato.** Isso seria fine-tuning com imagens rotuladas, bem mais trabalhoso.
