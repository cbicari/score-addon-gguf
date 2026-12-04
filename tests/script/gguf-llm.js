// A document with the Language Model (GGUF) node, built and played by
// ossia score's --script (gguf-llm.sh prepends MODEL, OUT_DIR, IN_PORT,
// OUT_PORT). MODEL is relative to the document, saved in OUT_DIR first, as a
// project carrying its models would have it. The node's Response and Status
// go to an OSC device, read back here; the result is printed for the
// harness. `var` only.

var FL = 705600000; // flicks per second
var GGUF_LLM = "6c341a7b-5d35-4499-af20-1b4bf89017dd";

Score.createOSCDevice("llm", "127.0.0.1", IN_PORT, OUT_PORT);
Score.createAddress("llm:/response", "string");
Score.createAddress("llm:/status", "string");

Score.saveAs(OUT_DIR + "/gguf-llm.score");
var root = Score.rootInterval();
Score.setIntervalDuration(root, 300 * FL);
var node = Score.createProcess(root, GGUF_LLM, "");
if (!node) {
  console.log("GGUF-RESULT=no-node");
  Qt.exit(3);
}

Score.setValue(Score.inlet(node, "Model"), MODEL);
Score.setValue(Score.inlet(node, "Temperature"), 0.0);
Score.setValue(Score.inlet(node, "Max tokens"), 24);
Score.setValue(Score.inlet(node, "GPU layers"), 0);
Score.setValue(Score.inlet(node, "Partial mode"), 2); // Token
Score.setValue(Score.inlet(node, "Prompt"), "Once upon a time");
Score.setAddress(Score.outlet(node, "Response"), "llm:/response");
Score.setAddress(Score.outlet(node, "Status"), "llm:/status");
Score.saveAs(OUT_DIR + "/gguf-llm.score");

var started = Date.now();
var timer = Qt.createQmlObject('import QtQml; Timer { repeat: true; interval: 200 }', Score, "poll");
timer.triggered.connect(function() {
  var response = Device.read("llm:/response");
  var status = Device.read("llm:/status");
  if (response !== undefined && response !== null && String(response).length > 0) {
    timer.running = false;
    console.log("GGUF-STATUS=" + status);
    console.log("GGUF-RESPONSE=" + JSON.stringify(String(response)));
    console.log("GGUF-RESULT=ok");
    Score.stop();
    Qt.exit(0);
  } else if (Date.now() - started > 90000) {
    timer.running = false;
    console.log("GGUF-STATUS=" + status);
    console.log("GGUF-RESULT=timeout");
    Score.stop();
    Qt.exit(1);
  }
});
timer.running = true;
Score.play();
