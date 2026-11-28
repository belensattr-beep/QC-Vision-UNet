#include <Arduino.h>
#include <string.h>

#ifndef QC_DIFUSA
#define QC_DIFUSA 5
#endif
#ifndef QC_RASANTE
#define QC_RASANTE 9
#endif
#ifndef QC_VERDE
#define QC_VERDE 6
#endif
#ifndef QC_ROJO
#define QC_ROJO 7
#endif
#ifndef QC_RELAY_ON
#define QC_RELAY_ON LOW
#endif
#ifndef QC_VERDE_ON
#define QC_VERDE_ON LOW
#endif
#ifndef QC_ROJO_ON
#define QC_ROJO_ON LOW
#endif
#ifndef QC_BAUD
#define QC_BAUD 115200
#endif
constexpr uint8_t DIFUSA = QC_DIFUSA, RASANTE = QC_RASANTE, VERDE = QC_VERDE, ROJO = QC_ROJO;
constexpr uint8_t RELAY_ON = QC_RELAY_ON, RELAY_OFF = RELAY_ON == LOW ? HIGH : LOW;
static_assert(DIFUSA != RASANTE && DIFUSA != VERDE && DIFUSA != ROJO &&
              RASANTE != VERDE && RASANTE != ROJO && VERDE != ROJO, "Pines repetidos");
constexpr uint8_t VERDE_ON = QC_VERDE_ON, VERDE_OFF = VERDE_ON == LOW ? HIGH : LOW;
constexpr uint8_t ROJO_ON = QC_ROJO_ON, ROJO_OFF = ROJO_ON == LOW ? HIGH : LOW;
constexpr unsigned long WATCHDOG_MS = 5000, DIAG_MS = 900;
char line[64];
size_t used = 0;
bool overflow = false, diagnostic = false;
unsigned long lastCommand = 0, diagSince = 0;
const char* light = "OFF";
const char* indicator = "REVISION";

void lightsOff() {
  digitalWrite(DIFUSA, RELAY_OFF);
  digitalWrite(RASANTE, RELAY_OFF);
  light = "OFF";
}

void indicatorsOff() {
  digitalWrite(VERDE, VERDE_OFF);
  digitalWrite(ROJO, ROJO_OFF);
  diagnostic = false;
  indicator = "REVISION";
}

void safeError() {
  lightsOff();
  indicatorsOff();
  indicator = "ERROR";
}

void execute() {
  char* command = strchr(line, ' ');
  if (!command) {
    safeError();
    return;
  }
  *command++ = '\0';
  bool ok = true;
  bool status = strcmp(command, "ESTADO") == 0;
  if (!strcmp(command, "LUZ_DIFUSA") || !strcmp(command, "LUZ_RASANTE")) {
    lightsOff();
    indicatorsOff();
    delay(80);
    bool diffuse = !strcmp(command, "LUZ_DIFUSA");
    digitalWrite(diffuse ? DIFUSA : RASANTE, RELAY_ON);
    light = diffuse ? "DIFUSA" : "RASANTE";
  } else if (!strcmp(command, "APAGAR_LUCES")) {
    lightsOff();
  } else if (!strcmp(command, "REVISION")) {
    indicatorsOff();
  } else if (!strcmp(command, "AVISO_REVISION")) {
    lightsOff();
    indicatorsOff();
    digitalWrite(ROJO, ROJO_ON);
    indicator = "AVISO_REVISION";
  } else if (!strcmp(command, "ERROR")) {
    safeError();
  } else if (!strcmp(command, "ACEPTAR") || !strcmp(command, "RECHAZAR")) {
    if (strcmp(light, "OFF")) {
      safeError();
      ok = false;
    } else {
      indicatorsOff();
      bool accepted = !strcmp(command, "ACEPTAR");
      if (accepted) digitalWrite(VERDE, VERDE_ON);
      else digitalWrite(ROJO, ROJO_ON);
      indicator = accepted ? "ACEPTAR" : "RECHAZAR";
    }
  } else if (!strcmp(command, "DIAG_VERDE") || !strcmp(command, "DIAG_ROJO")) {
    indicatorsOff();
    bool green = !strcmp(command, "DIAG_VERDE");
    if (green) digitalWrite(VERDE, VERDE_ON);
    else digitalWrite(ROJO, ROJO_ON);
    indicator = green ? "DIAG_VERDE" : "DIAG_ROJO";
    diagnostic = true;
    diagSince = millis();
  } else if (!status && strcmp(command, "PING")) {
    safeError();
    ok = false;
  }
  if (ok) lastCommand = millis();
  Serial.print(ok ? "OK " : "ERROR ");
  Serial.print(line);
  if (status) {
    Serial.print(' ');
    Serial.print(light);
    Serial.print(' ');
    Serial.print(indicator);
  }
  Serial.println();
}

void setup() {
  digitalWrite(DIFUSA, RELAY_OFF);
  digitalWrite(RASANTE, RELAY_OFF);
  pinMode(DIFUSA, OUTPUT);
  pinMode(RASANTE, OUTPUT);
  digitalWrite(VERDE, VERDE_OFF);
  pinMode(VERDE, OUTPUT);
  digitalWrite(ROJO, ROJO_OFF);
  pinMode(ROJO, OUTPUT);
  lightsOff();
  indicatorsOff();
  Serial.begin(QC_BAUD);
}

void loop() {
  unsigned long now = millis();
  if (now - lastCommand >= WATCHDOG_MS) safeError();
  if (diagnostic && now - diagSince >= DIAG_MS) indicatorsOff();
  if (!Serial.available()) return;
  int byte = Serial.read();
  if (byte == '\n') {
    if (overflow) safeError();
    if (!overflow && used) {
      line[used] = '\0';
      execute();
    }
    used = 0;
    overflow = false;
  } else if (byte != '\r' && !overflow) {
    if (used < sizeof(line) - 1) line[used++] = static_cast<char>(byte);
    else overflow = true;
  }
}

