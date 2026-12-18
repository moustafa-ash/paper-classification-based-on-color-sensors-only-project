"use strict";

const channels = ["red_hz", "green_hz", "blue_hz", "clear_hz"];
const number = new Intl.NumberFormat(undefined, { minimumFractionDigits: 1 });
const connect = document.querySelector("#connect");
const sample = document.querySelector("#sample");
const status = document.querySelector("#status");
const help = document.querySelector("#connection-help");
const notice = document.querySelector("#notice");
const paperType = document.querySelector("#paper-type");
const detail = document.querySelector("#result-detail");
const sourceTag = document.querySelector("#source");
const history = document.querySelector("#history");
const rows = document.querySelector("#history-rows");
let port;
let reader;
let closing = false;
let samples;
let sampleIndex = 0;

function setNotice(message) {
  notice.textContent = message;
  notice.hidden = !message;
}

function setReadings(readings) {
  for (const channel of channels) {
    document.getElementById(channel).textContent = readings ? number.format(readings[channel]) : "—";
  }
}

function setResult(label, message, source) {
  paperType.textContent = label;
  detail.textContent = message;
  sourceTag.textContent = source;
  sourceTag.hidden = !source;
}

async function fetchJson(url, options) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout(10000) });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The local server returned an error.");
  return body;
}

async function classify(readings, source) {
  setNotice("");
  setReadings(readings);
  setResult("Classifying…", "Analyzing the four sensor frequencies.", source);
  try {
    const result = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readings),
    });
    const label = result.paper_type[0].toUpperCase() + result.paper_type.slice(1);
    const time = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
    setResult(label, source === "Recorded sample" ? "Prediction for a recorded development scan." : "Prediction for the latest scanner reading.", source);
    const row = rows.insertRow(0);
    for (const text of [time, label, source]) row.insertCell().textContent = text;
    if (rows.rows.length > 10) rows.deleteRow(-1);
    history.hidden = false;
  } catch (error) {
    setResult("Prediction unavailable", "The sensor readings are shown beside the result.", source);
    setNotice(error.message);
  }
}

async function handleLine(line) {
  if (line === "SCAN_BEGIN") {
    setNotice("");
    setReadings(null);
    setResult("Scanning…", "Reading the four sensor channels.", "USB scanner");
  } else if (line.startsWith("ERROR,")) {
    setReadings(null);
    setResult("Scan failed", "Adjust the sheet and press SCAN again.", "USB scanner");
    setNotice(line.slice("ERROR,".length));
  } else if (line.startsWith("SCAN,")) {
    const fields = line.split(",").slice(1);
    const values = fields.map(Number);
    if (values.length !== channels.length || values.some(value => !Number.isFinite(value) || value <= 0)) {
      setReadings(null);
      setResult("Incomplete scan", "Press SCAN to capture a new reading.", "USB scanner");
      setNotice("The scanner must send four positive frequencies.");
      return;
    }
    const readings = Object.fromEntries(channels.map((channel, index) => [channel, values[index]]));
    await classify(readings, "USB scanner");
  }
}

async function readPort() {
  const decoder = new TextDecoder();
  let pending = "";
  let discardLine = false;
  reader = port.readable.getReader();
  try {
    while (!closing) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + decoder.decode(value, { stream: true })).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (closing) break;
        if (!discardLine && line.length <= 512) await handleLine(line.trim());
        discardLine = false;
      }
      if (pending.length > 512) {
        pending = "";
        discardLine = true;
      }
    }
  } finally {
    reader.releaseLock();
    reader = undefined;
  }
}

connect.addEventListener("click", async () => {
  if (port) {
    closing = true;
    connect.disabled = true;
    try {
      await reader?.cancel();
    } catch {
      // The device can disappear while it is being disconnected.
    }
    return;
  }
  if (!navigator.serial) {
    setNotice("Open this page in desktop Chrome or Edge to connect a USB scanner.");
    return;
  }
  connect.disabled = true;
  sample.disabled = true;
  setNotice("");
  let opened = false;
  try {
    port = await navigator.serial.requestPort();
    await port.open({ baudRate: 115200 });
    opened = true;
    status.classList.add("online");
    status.lastElementChild.textContent = "Scanner connected";
    connect.textContent = "Disconnect scanner";
    connect.disabled = false;
    help.textContent = "Ready. Insert a sheet and press SCAN.";
    await readPort();
    if (!closing) throw new Error("Scanner disconnected. Reconnect it to continue.");
  } catch (error) {
    if (!closing && error.name !== "NotFoundError") {
      setNotice(opened
        ? "Scanner connection lost. Reconnect the USB cable and try again."
        : "Could not open the port. Close Arduino Serial Monitor or any other app using it.");
    }
  } finally {
    if (opened) {
      try {
        await port.close();
      } catch {
        // An unplugged device can already be closed.
      }
    }
    if (paperType.textContent === "Scanning…") {
      setResult("Scan interrupted", "Reconnect the scanner and scan the sheet again.", "USB scanner");
    }
    port = undefined;
    closing = false;
    status.classList.remove("online");
    status.lastElementChild.textContent = "Scanner offline";
    connect.textContent = "Connect scanner";
    help.textContent = "Use USB with Chrome or Edge.";
    connect.disabled = false;
    sample.disabled = false;
  }
});

sample.addEventListener("click", async () => {
  sample.disabled = true;
  connect.disabled = true;
  try {
    samples ??= await fetchJson("/api/samples");
    await classify(samples[sampleIndex % samples.length], "Recorded sample");
    sampleIndex += 1;
  } catch (error) {
    setNotice(error.message);
  } finally {
    sample.disabled = false;
    connect.disabled = false;
  }
});
