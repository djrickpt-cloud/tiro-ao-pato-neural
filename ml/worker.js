// Worker de visão computacional do Tiro ao Pato.
// Mesmo pipeline do módulo 04 da pós ("Como vencer qualquer jogo", Erick Wendel):
// print do canvas -> tensor 640x640 -> YOLOv5n (TensorFlow.js) -> caixas -> centro -> tiro.
// Roda numa thread separada para o jogo não travar enquanto o modelo pensa.

importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');

const MODEL_PATH = 'yolov5n_web_model/model.json';
const LABELS_PATH = 'yolov5n_web_model/labels.json';
const INPUT_MODEL_DIMENSIONS = 640;

// Ajustáveis pela página (mensagem 'config')
let classThreshold = 0.4;
// O YOLO não conhece "pato": nos patos desenhados ele costuma ver pipa ou pássaro
let targetLabels = ['kite', 'bird'];

let _labels = [];
let _model = null;

async function loadModelAndLabels() {
    try {
        await tf.ready();
        _labels = await (await fetch(LABELS_PATH)).json();
        _model = await tf.loadGraphModel(MODEL_PATH);

        // Aquecimento: a primeira execução compila e guarda em cache
        const dummyInput = tf.ones(_model.inputs[0].shape);
        const out = await _model.executeAsync(dummyInput);
        tf.dispose([dummyInput, ...[].concat(out)]);

        postMessage({ type: 'model-loaded', backend: tf.getBackend() });
    } catch (err) {
        postMessage({ type: 'model-error', message: String(err && err.message || err) });
    }
}

/**
 * Imagem -> tensor no formato do YOLO [1, 640, 640, 3], valores entre 0 e 1.
 * tf.tidy descarta sozinho os tensores intermediários.
 */
function preprocessImage(input) {
    return tf.tidy(() => {
        const image = tf.browser.fromPixels(input);
        return tf.image
            .resizeBilinear(image, [INPUT_MODEL_DIMENSIONS, INPUT_MODEL_DIMENSIONS])
            .div(255)
            .expandDims(0);
    });
}

async function runInference(tensor) {
    const output = await _model.executeAsync(tensor);
    tf.dispose(tensor);

    // As 3 primeiras saídas: caixas, pontuações e classes
    const [boxes, scores, classes] = output.slice(0, 3);
    const [boxesData, scoresData, classesData] = await Promise.all([
        boxes.data(),
        scores.data(),
        classes.data(),
    ]);
    output.forEach(t => t.dispose());

    return { boxes: boxesData, scores: scoresData, classes: classesData };
}

/**
 * Filtra pela confiança e pelas classes-alvo, converte a caixa normalizada
 * para pixels da tela e devolve o centro (onde atirar).
 * Gerador: cada alvo sai assim que é processado.
 */
function* processPrediction({ boxes, scores, classes }, width, height) {
    for (let index = 0; index < scores.length; index++) {
        if (scores[index] < classThreshold) continue;

        const label = _labels[classes[index]];
        if (!targetLabels.includes(label)) continue;

        let [x1, y1, x2, y2] = boxes.slice(index * 4, (index + 1) * 4);
        x1 *= width;
        x2 *= width;
        y1 *= height;
        y2 *= height;

        yield {
            x: x1 + (x2 - x1) / 2,
            y: y1 + (y2 - y1) / 2,
            box: [x1, y1, x2, y2],
            label,
            score: Number((scores[index] * 100).toFixed(2)),
        };
    }
}

loadModelAndLabels();

self.onmessage = async ({ data }) => {
    if (data.type === 'config') {
        if (typeof data.threshold === 'number') classThreshold = data.threshold;
        if (Array.isArray(data.labels)) targetLabels = data.labels;
        return;
    }
    if (data.type !== 'predict') return;
    if (!_model) {
        data.image.close && data.image.close();
        postMessage({ type: 'done', count: 0, ms: 0, frame: data.frame });
        return;
    }

    const inicio = performance.now();
    const { width, height } = data.image;
    const input = preprocessImage(data.image);
    data.image.close && data.image.close();
    const inferenceResults = await runInference(input);

    let count = 0;
    for (const prediction of processPrediction(inferenceResults, width, height)) {
        count++;
        postMessage({ type: 'prediction', frame: data.frame, ...prediction });
    }

    // Melhor palpite de qualquer classe (ajuda a entender o que o modelo está vendo)
    let best = -1;
    for (let i = 0; i < inferenceResults.scores.length; i++) {
        if (best < 0 || inferenceResults.scores[i] > inferenceResults.scores[best]) best = i;
    }
    postMessage({
        type: 'done',
        frame: data.frame,
        count,
        ms: Math.round(performance.now() - inicio),
        top: best >= 0 ? { label: _labels[inferenceResults.classes[best]], score: Math.round(inferenceResults.scores[best] * 100) } : null,
    });
};
