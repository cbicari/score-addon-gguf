// Writes gguf-llm.score, the example project, with ossia score's scripting
// API. From this folder:
//
//   ossia-score --no-gui --no-restore --script make-example.js
//
// OUT_DIR may be set by a line prepended to this file; otherwise the project
// is written in the current folder. `var` only.

if (typeof OUT_DIR === "undefined")
  var OUT_DIR = ".";

var FL = 705600000; // flicks per second
var GGUF_LLM = "6c341a7b-5d35-4499-af20-1b4bf89017dd";

// The node's outputs go to the parameters of an OSC device, "llm", so the
// Device Explorer shows them, and other software can receive them: score
// sends them to 127.0.0.1:9997 (and listens on 9996, the OSC device's
// defaults).
Score.createOSCDevice("llm", "127.0.0.1", 9996, 9997);
Score.createAddress("llm:/response", "string");
Score.createAddress("llm:/partial", "string");
Score.createAddress("llm:/status", "string");
Score.createAddress("llm:/tokens_per_second", "float");
Score.createAddress("llm:/generating", "bool");
Score.createAddress("llm:/memory", "string");

// Saved first: the model path below is relative to the project's folder.
Score.saveAs(OUT_DIR + "/gguf-llm.score");

// The node in a box of the scenario, for 10 minutes. The box starts from the
// scenario's start state: a box on its own (Score.createBox) did not play.
var root = Score.rootInterval();
Score.setIntervalDuration(root, 610 * FL);
var scenario = Score.process(root, 0);
var box = Score.createIntervalAfter(Score.startState(scenario), "600s", 0.05);
Score.setName(box, "Language model");
var node = Score.createProcess(box, GGUF_LLM, "");

Score.setValue(Score.inlet(node, "Model"), "models/Qwen3-0.6B-Q8_0.gguf");
Score.setValue(Score.inlet(node, "System prompt"), "You are a poet. Answer in two sentences.");
Score.setValue(Score.inlet(node, "Prompt"), "Describe the sea at night.");
Score.setValue(Score.inlet(node, "Thinking"), 2); // Off
Score.setValue(Score.inlet(node, "Max tokens"), 128);
Score.setValue(Score.inlet(node, "Context size"), 2048);
Score.setValue(Score.inlet(node, "Partial mode"), 0); // Sentence

Score.setAddress(Score.outlet(node, "Response"), "llm:/response");
Score.setAddress(Score.outlet(node, "Partial"), "llm:/partial");
Score.setAddress(Score.outlet(node, "Status"), "llm:/status");
Score.setAddress(Score.outlet(node, "Tokens/sec"), "llm:/tokens_per_second");
Score.setAddress(Score.outlet(node, "Generating"), "llm:/generating");
Score.setAddress(Score.outlet(node, "Memory"), "llm:/memory");

// Saved again once the event loop has run: createAddress adds the address to
// the device, and the device's tree in the document, the one saved, only gets
// it from there afterwards. Saved now, the project would have no addresses.
var later = Qt.createQmlObject("import QtQml; Timer { interval: 500 }", Score, "later");
later.triggered.connect(function() {
  Score.saveAs(OUT_DIR + "/gguf-llm.score");
  console.log("written " + OUT_DIR + "/gguf-llm.score");
  Qt.exit(0);
});
later.running = true;
