// ============================================================================
// Kapitel 19 – Ansatz A mit JavaScript Scripting (openHAB 5)
// Datei: $OPENHAB_CONF/automation/js/kinect_mqtt.js
// Nur EINE Sprachvariante (DSL, JS oder Python) gleichzeitig aktivieren!
// ============================================================================

const KANAL = "mqtt:topic:mosquitto:kinect_wohnzimmer";
const RAUM = "iMultimedia";
const LICHT = `${RAUM}_Hue_Lampen_Schalter`;
const MUSIK = `${RAUM}_Sonos_Lautsprecher_Steuerung`;
const LAUT = `${RAUM}_Sonos_Lautsprecher_Lautstaerke`;

const signal = (name) => items.Kinect_Wohnzimmer_Signal.sendCommand(name);
const umschalten = (name) => {
  const item = items.getItem(name);
  item.sendCommand(item.state === "ON" ? "OFF" : "ON");
};

const AKTIONEN = {
  "tuer_schalter:enter": () => { umschalten(LICHT); signal("ok"); },
  "klatschen:double": () => { umschalten(LICHT); signal("ok"); },
  "sofa_ecke:hold": () => items.iSzene_Kinoabend.sendCommand("ON"),
  "wischen:right": () => items.getItem(MUSIK).sendCommand("NEXT"),
  "sprache:command=gute nacht": () => items.iSzene_Gute_Nacht.sendCommand("ON"),
  // ...
  "wischen:left": () => items.getItem(MUSIK).sendCommand("PREVIOUS"),
  "kreis:cw": () => items.getItem(LAUT).sendCommand("INCREASE"),
  "kreis:ccw": () => items.getItem(LAUT).sendCommand("DECREASE"),
  "druecken:push": () => items.getItem(MUSIK).sendCommand("PAUSE"),
  "sprache:command=licht an": () => items.getItem(LICHT).sendCommand("ON"),
  "sprache:command=licht aus": () => items.getItem(LICHT).sendCommand("OFF"),
  "sprache:command=fernseher aus": () => items.iMultimedia_Samsung_TV_Power.sendCommand("OFF"),
};

rules.JSRule({
  name: "Kinect Wohnzimmer: Ereignisse (JS)",
  triggers: [triggers.ChannelEventTrigger(`${KANAL}:event`)],
  execute: (event) => {
    const ev = event.receivedEvent;
    if (AKTIONEN[ev]) AKTIONEN[ev]();
  },
});

rules.JSRule({
  name: "Kinect Wohnzimmer: Dimmen (JS)",
  triggers: [triggers.ChannelEventTrigger(`${KANAL}:json`)],
  execute: (event) => {
    const e = JSON.parse(event.receivedEvent);
    if (e.name !== "dimmen") return;
    if (e.kind === "level" || e.kind === "end") {
      items.iMultimedia_Hue_Lampen_Helligkeit.sendCommand(String(e.value));
    }
    if (e.kind === "start") signal("active");
    if (e.kind === "end") signal("idle");
  },
});

rules.JSRule({
  name: "Kinect Wohnzimmer: Alarm und Privatsphäre (JS)",
  triggers: [triggers.ItemStateChangeTrigger("iSmartHome_Alarm"),
             triggers.ItemStateChangeTrigger("iKinect_Pause")],
  execute: (event) => {
    if (event.itemName === "iSmartHome_Alarm") {
      signal(items.iSmartHome_Alarm.state === "ON" ? "alarm" : "idle");
    } else {
      items.Kinect_Wohnzimmer_Pause.sendCommand(items.iKinect_Pause.state === "ON" ? "ON" : "OFF");
    }
  },
});
