/* =====================================================================
   WASTE SCANNER - how it works
   1. A FAST model (COCO-SSD) finds objects and their boxes. It starts in seconds.
   2. A BIGGER model (CLIP) loads in the background. When ready, it looks at the
      cropped item and names it from our waste lists (about 50 items).
   3. The page shows the item name, its waste type, a colored background,
      and white corner brackets around the item.
   ===================================================================== */


// ---------- 1. LOAD THE BIGGER MODEL TOOLS (CLIP) ----------
import {
  AutoTokenizer, AutoProcessor,
  CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';


// ---------- 2. SETTINGS (safe to change) ----------
const MODEL_NAME = 'Xenova/clip-vit-base-patch32';
const MIN_CONFIDENCE = 0.3;   // CLIP must be at least 30% sure
const CLIP_DELAY = 600;       // milliseconds to wait between CLIP checks
const WHITE = 'rgb(255, 255, 255)';       // bracket color
const SHADOW = 'rgb(0 0 0 / 60%)';        // soft dark edge so brackets show on light items


// ---------- 3. WASTE LISTS (add your own items, separated by commas) ----------
const WASTE = {
  'Biodegradable': 'banana peel, fruit, vegetable, leftover food, eggshell, dry leaves, grass cuttings, twig, coconut shell, fish bones, used tissue paper, coffee grounds',
  'Recyclable': 'plastic bottle, glass bottle, glass jar, aluminum can, tin can, cardboard box, sheet of paper, newspaper, notebook, book, plastic container, scrap metal',
  'Non-biodegradable': 'candy wrapper, snack chip bag, plastic sachet, styrofoam container, plastic straw, plastic bag, plastic spoon or fork, toothbrush, ballpoint pen, rubber slipper, broken ceramic, face mask',
  'Hazardous': 'battery, light bulb, fluorescent tube, mobile phone, charger or cable, laptop, remote control, medicine pills, syringe, aerosol spray can, paint can, pesticide bottle, lighter'
};

// Things that are NOT waste. If CLIP picks one of these, we show nothing.
const NOT_WASTE = ['empty table', 'plain wall', 'room', 'floor', "person's face", 'human hand'];

// Short list used by the FAST model while the bigger model is still loading
const QUICK_LIST = {
  'bottle': 'Recyclable', 'wine glass': 'Recyclable', 'book': 'Recyclable',
  'banana': 'Biodegradable', 'apple': 'Biodegradable', 'orange': 'Biodegradable', 'carrot': 'Biodegradable',
  'fork': 'Non-biodegradable', 'spoon': 'Non-biodegradable', 'toothbrush': 'Non-biodegradable',
  'cell phone': 'Hazardous', 'laptop': 'Hazardous', 'remote': 'Hazardous'
};


// ---------- 4. TURN THE LISTS INTO ONE BIG LIST ----------
// Each entry looks like: { name: 'battery', category: 'Hazardous' }
const allItems = [];

for (const category in WASTE) {
  const names = WASTE[category].split(', ');
  for (const name of names) {
    allItems.push({ name: name, category: category });
  }
}
for (const name of NOT_WASTE) {
  allItems.push({ name: name, category: '' });   // empty category = not waste
}


// ---------- 5. FIND THE PAGE PARTS ----------
const video = document.getElementById('video');
const overlay = document.getElementById('overlay');
const resultText = document.getElementById('result');
const hintText = document.getElementById('hint');
const startButton = document.getElementById('start');

const drawing = overlay.getContext('2d');       // pen for drawing the brackets

// A small hidden picture (224 x 224) where we paste the cropped item for CLIP
const cropCanvas = document.createElement('canvas');
cropCanvas.width = 224;
cropCanvas.height = 224;
const cropDrawing = cropCanvas.getContext('2d');


// ---------- 6. MEMORY (values the program remembers) ----------
let fastModel;                  // the fast object finder
let processor, visionModel;     // CLIP parts that read pictures
let textNumbers;                // CLIP's numbers for every name in allItems
let clipReady = false;          // becomes true when CLIP has finished loading
let statusMessage = 'Place one item in view.';

let lastClipTime = 0;           // when CLIP last checked
let previousGuess = null;       // CLIP's guess from the scan before
let confirmedItem = null;       // the guess we trust (2 scans in a row agreed)
let smoothBox = null;           // box position, smoothed so brackets move gently


// ---------- 7. START BUTTON ----------
startButton.addEventListener('click', async function () {
  startButton.disabled = true;
  try {
    resultText.textContent = 'Starting...';

    // Turn on the camera (the back camera on phones)
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } }
    });
    await video.play();

    // Load the fast model, then start scanning right away
    fastModel = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
    startButton.hidden = true;
    scanLoop();

    // Load the bigger model in the background (scanning keeps working meanwhile)
    loadClip();
  } catch (error) {
    console.error(error);
    resultText.textContent = 'Could not start';
    hintText.textContent = error.message;
    startButton.disabled = false;
  }
});


// ---------- 8. LOAD THE BIGGER MODEL (CLIP) ----------
// Shows download percentage while it loads
function showProgress(info) {
  if (info.status === 'progress' && info.file.endsWith('.onnx')) {
    statusMessage = 'Improving accuracy: ' + Math.round(info.progress) + '%';
  }
}

async function loadClip() {
  try {
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL_NAME);
    const textModel = await CLIPTextModelWithProjection.from_pretrained(MODEL_NAME,
      { dtype: 'q8', progress_callback: showProgress });
    processor = await AutoProcessor.from_pretrained(MODEL_NAME);
    visionModel = await CLIPVisionModelWithProjection.from_pretrained(MODEL_NAME,
      { dtype: 'q8', progress_callback: showProgress });

    // Turn every name into numbers ONCE, so later scans are quick
    const sentences = allItems.map(function (item) { return 'a photo of a ' + item.name; });
    const output = await textModel(tokenizer(sentences, { padding: true, truncation: true }));
    textNumbers = output.text_embeds.normalize(2, -1).tolist();

    clipReady = true;
    statusMessage = 'Place one item in view.';
  } catch (error) {
    console.error(error);
    statusMessage = 'Basic mode only (13 items).';
  }
}


// ---------- 9. NAME THE ITEM USING CLIP ----------
// "box" is [left, top, width, height] of the item in the video
async function identifyWithClip(box) {
  const left = box[0], top = box[1], width = box[2], height = box[3];

  // Step A: cut out a square around the item (a little bigger than the item)
  let side = Math.max(width, height) * 1.15;
  side = Math.min(side, video.videoWidth, video.videoHeight);
  let cropLeft = left + width / 2 - side / 2;
  let cropTop = top + height / 2 - side / 2;
  cropLeft = Math.max(0, Math.min(cropLeft, video.videoWidth - side));    // keep inside the video
  cropTop = Math.max(0, Math.min(cropTop, video.videoHeight - side));
  cropDrawing.drawImage(video, cropLeft, cropTop, side, side, 0, 0, 224, 224);

  // Step B: turn the cut-out picture into numbers
  const inputs = await processor(RawImage.fromCanvas(cropCanvas).rgb());
  const output = await visionModel(inputs);
  const pictureNumbers = output.image_embeds.normalize(2, -1).tolist()[0];

  // Step C: compare the picture's numbers with every name's numbers.
  // The better the match, the higher the score.
  const scores = [];
  let totalScore = 0;
  for (let i = 0; i < allItems.length; i++) {
    let match = 0;
    for (let j = 0; j < pictureNumbers.length; j++) {
      match += textNumbers[i][j] * pictureNumbers[j];
    }
    const score = Math.exp(100 * match);
    scores.push(score);
    totalScore += score;
  }

  // Step D: find the best match and how sure we are (0 to 1)
  let bestIndex = 0;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[bestIndex]) bestIndex = i;
  }
  const best = allItems[bestIndex];
  const confidence = scores[bestIndex] / totalScore;

  // Step E: only accept real waste items that CLIP is sure about
  let guess = null;
  if (best.category !== '' && confidence >= MIN_CONFIDENCE) {
    guess = best;
  }

  // Step F: trust a guess only if the scan before gave the same answer.
  // This stops the text from flickering.
  const guessName = guess ? guess.name : null;
  const previousName = previousGuess ? previousGuess.name : null;
  if (guessName === previousName) {
    confirmedItem = guess;
  }
  previousGuess = guess;
}


// ---------- 10. DRAW THE CORNER BRACKETS ----------
function drawCorners(box) {
  const left = box[0], top = box[1], width = box[2], height = box[3];
  const right = left + width, bottom = top + height;
  const length = Math.min(width, height) * 0.25;   // each bracket arm is 25% of the box

  drawing.lineWidth = Math.max(4, overlay.width / 110);
  drawing.lineCap = 'round';
  drawing.strokeStyle = WHITE;
  drawing.shadowColor = SHADOW;
  drawing.shadowBlur = 6;

  drawing.beginPath();
  // top-left corner
  drawing.moveTo(left + length, top); drawing.lineTo(left, top); drawing.lineTo(left, top + length);
  // top-right corner
  drawing.moveTo(right - length, top); drawing.lineTo(right, top); drawing.lineTo(right, top + length);
  // bottom-left corner
  drawing.moveTo(left + length, bottom); drawing.lineTo(left, bottom); drawing.lineTo(left, bottom - length);
  // bottom-right corner
  drawing.moveTo(right - length, bottom); drawing.lineTo(right, bottom); drawing.lineTo(right, bottom - length);
  drawing.stroke();
}


// ---------- 11. THE MAIN LOOP (repeats again and again) ----------
async function scanLoop() {
  try {
    // Part 1: find objects with the fast model.
    // Ignore people and weak guesses, then put the BIGGEST first.
    // The biggest object is the one closest to the camera.
    const allObjects = await fastModel.detect(video);
    const objects = [];
    for (const object of allObjects) {
      if (object.class !== 'person' && object.score >= 0.4) objects.push(object);
    }
    objects.sort(function (a, b) {
      return b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3];
    });

    // Part 2: choose the box. If the fast model found nothing (for example a battery),
    // use a square in the middle of the screen instead.
    let box;
    if (objects.length > 0) {
      box = objects[0].bbox;
    } else {
      const side = Math.min(video.videoWidth, video.videoHeight) * 0.6;
      box = [(video.videoWidth - side) / 2, (video.videoHeight - side) / 2, side, side];
    }

    // Part 3: decide what the item is
    let found = null;
    if (clipReady) {
      // Bigger model is ready: use it (but not too often, to keep things smooth)
      if (performance.now() - lastClipTime > CLIP_DELAY) {
        lastClipTime = performance.now();
        await identifyWithClip(box);
      }
      found = confirmedItem;
    } else if (objects.length > 0 && QUICK_LIST[objects[0].class]) {
      // Bigger model is still loading: use the quick list
      found = { name: objects[0].class, category: QUICK_LIST[objects[0].class] };
    }

    // Part 4: show the answer.
    // Clear the old brackets only NOW, right before drawing the new ones,
    // so they do not disappear while the models are busy thinking.
    overlay.width = video.videoWidth;     // changing the size also clears the drawing
    overlay.height = video.videoHeight;

    // Draw brackets whenever an object is detected, even before it is named
    if (objects.length > 0 || found) {
      // Move the shown box 50% of the way toward the new box (smooth movement)
      if (smoothBox === null) {
        smoothBox = box;
      } else {
        smoothBox = [
          smoothBox[0] + (box[0] - smoothBox[0]) * 0.5,
          smoothBox[1] + (box[1] - smoothBox[1]) * 0.5,
          smoothBox[2] + (box[2] - smoothBox[2]) * 0.5,
          smoothBox[3] + (box[3] - smoothBox[3]) * 0.5
        ];
      }
      drawCorners(smoothBox);
    } else {
      smoothBox = null;
    }

    // Show the name and the background color
    if (found) {
      // The class name (like "hazardous") picks the background color in style.css
      document.body.className = found.category.toLowerCase();
      resultText.textContent = found.name.charAt(0).toUpperCase() + found.name.slice(1);
      hintText.textContent = found.category;
    } else if (objects.length > 0) {
      document.body.className = '';
      resultText.textContent = 'Identifying...';
      hintText.textContent = statusMessage;
    } else {
      document.body.className = '';
      resultText.textContent = 'No item identified';
      hintText.textContent = statusMessage;
    }
  } catch (error) {
    console.error(error);
  }

  // Run again in 50 milliseconds
  setTimeout(scanLoop, 50);
}
