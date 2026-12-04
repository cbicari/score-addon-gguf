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

// Saved first: the model path below is relative to the project's folder.
Score.saveAs(OUT_DIR + "/gguf-llm.score");

var root = Score.rootInterval();
Score.setIntervalDuration(root, 600 * FL);
var node = Score.createProcess(root, GGUF_LLM, "");

Score.setValue(Score.inlet(node, "Model"), "models/Qwen3-0.6B-Q8_0.gguf");
Score.setValue(Score.inlet(node, "System prompt"), "You are a poet. Answer in two sentences.");
Score.setValue(Score.inlet(node, "Prompt"), "Describe the sea at night.");
Score.setValue(Score.inlet(node, "Thinking"), 2); // Off
Score.setValue(Score.inlet(node, "Max tokens"), 128);
Score.setValue(Score.inlet(node, "Context size"), 2048);
Score.setValue(Score.inlet(node, "Partial mode"), 0); // Sentence

Score.saveAs(OUT_DIR + "/gguf-llm.score");
console.log("written " + OUT_DIR + "/gguf-llm.score");
Qt.exit(0);
