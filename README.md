# AARC-7 – Lokaler KI-Assistent im Stil der SCP Foundation

Ein vollständig lokaler Sprachassistent für Apple Silicon. Er steuert dein Smart Home über Home Assistant,
hört auf ein Aktivierungswort, antwortet mit Sprachausgabe – und klingt dabei wie ein kühles, bürokratisches
Archivsystem der SCP Foundation:

> *„Status acknowledged. Illumination in the kitchen zone has been activated. The change has been logged."*

**Keine Cloud, keine API-Kosten, keine Token-Gebühren.** Alles läuft auf deinem Mac.

| Baustein | Technik | Läuft auf |
|---|---|---|
| Sprachmodell (LLM) | Ollama (Standard: `qwen2.5:14b`), optional MLX | GPU (Metal) |
| Smart Home | Home Assistant REST + WebSocket | Netzwerk |
| Spracherkennung | faster-whisper (`small.en`, int8) | CPU |
| Sprachausgabe | Piper (`en_GB-alan-medium`) | CPU |
| Aktivierungswort | openWakeWord (`hey jarvis`) | CPU |
| Sprach-Erkennung (VAD) | WebRTC VAD | CPU |

---

## Inhalt

1. [Architektur](#1-architektur)
2. [Projektstruktur](#2-projektstruktur)
3. [Installation auf macOS (Apple Silicon)](#3-installation-auf-macos-apple-silicon)
4. [Ollama und empfohlene Modelle](#4-ollama-und-empfohlene-modelle)
5. [Home Assistant verbinden](#5-home-assistant-verbinden)
6. [Starten](#6-starten)
7. [Die SCP-Persönlichkeit anpassen](#7-die-scp-persönlichkeit-anpassen)
8. [Eigene Tools hinzufügen](#8-eigene-tools-hinzufügen)
9. [Durchsagen bei Ereignissen](#9-durchsagen-bei-ereignissen)
10. [Logging](#10-logging)
11. [Performance auf einem MacBook Air mit 24 GB](#11-performance-auf-einem-macbook-air-mit-24-gb)
12. [Alternative: MLX statt Ollama](#12-alternative-mlx-statt-ollama)
13. [Umzug auf einen Always-on-Rechner](#13-umzug-auf-einen-always-on-rechner)
14. [Fehlerbehebung](#14-fehlerbehebung)
15. [Sicherheit und Lizenzhinweis](#15-sicherheit-und-lizenzhinweis)

---

## 1. Architektur

```
 Mikrofon ─► Aktivierungswort ─► VAD (Satzende) ─► Whisper (Sprache→Text) ─┐
                                                                            ▼
 Text-Konsole ───────────────────────────────────────────────────► Agent-Schleife
                                                        (gesperrter System-Prompt, Gedächtnis,
                                                         Tool-Runden, Persona-Filter)
                                                            │                    │
                                        LLM-Backend ◄───────┘                    └──► Tool-Registry
                               (Ollama / MLX, automatisches                         (Licht, Heizung, Rollos,
                                Umschalten auf Ersatzmodell)                         Sensoren, Timer, Berichte…)
                                                            │                               │
      Lautsprecher ◄── Piper ◄── Satz-Zerleger ◄── Token-Stream             Home Assistant REST + WebSocket
      (Satz 2 wird erzeugt, während Satz 1 läuft;                          (Live-Zustände, Bereiche,
       Mikrofon während der Ausgabe stumm)                                  Durchsagen bei Ereignissen)
```

**Ablauf einer Anfrage:**

1. Das Aktivierungswort startet die Aufnahme. Die VAD erkennt das Satzende (0,8 s Stille).
2. Whisper wandelt die Sprache in Text um.
3. Der Agent schickt System-Prompt, Verlauf und Tool-Beschreibungen an das LLM.
4. Ruft das Modell ein Tool auf (z. B. `control_light`), wird es ausgeführt und das Ergebnis zurückgegeben.
5. Die Antwort wird **satzweise gestreamt**: Der erste Satz wird schon gesprochen, während das Modell noch schreibt.
6. Danach hört der Assistent 5 Sekunden lang ohne Aktivierungswort weiter (für Rückfragen).

**Wichtige Designentscheidungen:**

| Entscheidung | Grund |
|---|---|
| Eigene schlanke Agent-Schleife statt großem Framework | Weniger Abhängigkeiten, volle Kontrolle, leicht zu debuggen |
| Tools nehmen Klartext-Ziele („Küche“, „Leselampe“) | Kleine Modelle kennen keine Entity-IDs; ein Resolver übersetzt Namen und Bereiche |
| System-Prompt bleibt pro Sitzung byte-gleich | Ollama cached den verarbeiteten Prompt → nur die neue Frage muss gerechnet werden |
| Uhrzeit steht in einer kurzen Notiz an der letzten Frage | Hält den Cache gültig und spart einen Tool-Aufruf |
| Antworten, die wie roher Tool-JSON aussehen, werden zurückgehalten | Sonst würde der Lautsprecher `{"name": …}` vorlesen |
| Fehler werden in der Persona gemeldet | Statt Stille oder Stacktrace hörst du z. B. „Warning: the facility control network is unreachable.“ |

---

## 2. Projektstruktur

```
Alexa/
├── main.py                          Einstiegspunkt (CLI)
├── config/
│   ├── config.yaml                  Alle Einstellungen (nicht geheim)
│   └── personality/
│       ├── scp_archival.yaml        SCP-Persönlichkeit (Englisch, Standard)
│       └── scp_archival_de.yaml     Gleiche Persönlichkeit mit deutscher Ausgabe
├── scp_assistant/
│   ├── config.py                    YAML + .env laden und prüfen
│   ├── personality.py               System-Prompt, Standardsätze, Ausgabefilter
│   ├── text_processing.py           Satz-Zerleger, Text für Sprachausgabe aufbereiten
│   ├── logging_setup.py             App-Log + Interaktions-Log (JSONL)
│   ├── app.py                       Verdrahtet alle Komponenten
│   ├── announcements.py             Durchsagen (Timer, HA-Ereignisse)
│   ├── diagnostics.py               Systemprüfung (--check)
│   ├── llm/                         Ollama, OpenAI-kompatibel (MLX), Failover
│   ├── agent/                       Agent-Schleife, Gesprächsgedächtnis
│   ├── homeassistant/               REST/WebSocket-Client, Namens-Resolver, Inventar
│   ├── tools/                       Tool-Framework + Home-Assistant-, System-, Berichts-Tools
│   ├── voice/                       Mikrofon, VAD, Whisper, Piper, Aktivierungswort, Effekte
│   └── interfaces/                  Text-Konsole, Sprach-Schleife
├── scripts/fetch_models.py          Lädt Stimme, Whisper und Aktivierungswort-Modelle
├── deploy/                          launchd (macOS) und systemd (Linux) für Dauerbetrieb
├── tests/                           pytest-Tests (laufen ohne Netzwerk und Audio)
├── requirements.txt / pyproject.toml
└── .env.example                     Vorlage für Geheimnisse und Schnell-Einstellungen
```

---

## 3. Installation auf macOS (Apple Silicon)

**Voraussetzungen:** macOS 13 oder neuer, Apple-Silicon-Mac (M1–M4), ca. 15 GB freier Speicher.

```bash
# 1. Homebrew (falls noch nicht vorhanden): https://brew.sh
# 2. Python 3.11 oder 3.12 und Ollama installieren
brew install python@3.12 ollama

# 3. Projekt holen
git clone <repo-url> Alexa && cd Alexa

# 4. Virtuelle Umgebung anlegen und Abhängigkeiten installieren
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 5. Einstellungen anlegen
cp .env.example .env        # danach HA_URL und HA_TOKEN eintragen (Abschnitt 5)

# 6. Sprachmodelle herunterladen (einmalig, danach offline)
python scripts/fetch_models.py

# 7. Sprachmodell für Ollama laden (Abschnitt 4)
ollama pull qwen2.5:14b
ollama pull qwen2.5:7b      # Ersatzmodell

# 8. Alles prüfen
python main.py --check
```

`--check` zeigt für jede Komponente `[ NOMINAL ]`, `[ DEGRADED ]` oder `[ FAILURE ]` und sagt, was zu tun ist.

**Mikrofon-Freigabe:** Beim ersten Start im Sprachmodus fragt macOS nach dem Mikrofonzugriff für dein
Terminal (Terminal, iTerm, VS Code …). Falls nicht: *Systemeinstellungen → Datenschutz & Sicherheit →
Mikrofon* → dein Terminal aktivieren, Terminal neu starten.

> Nur Text-Modus, ohne Audio-Pakete: `pip install -e .` installiert die Kernpakete (und den Befehl
> `scp-assistant`); `pip install -e ".[voice]"` ergänzt später die Sprachpakete.

---

## 4. Ollama und empfohlene Modelle

Ollama läuft nach der Installation als Hintergrunddienst (`brew services start ollama` oder die Ollama-App).
Test: `ollama list` zeigt die installierten Modelle.

| Modell | Größe (Q4) | Tool-Aufrufe | Tempo (MacBook Air, Richtwert) | Empfehlung |
|---|---|---|---|---|
| `qwen2.5:14b` | ~9,0 GB | sehr zuverlässig | ~10–14 Token/s | **Standard** – beste Qualität und Persona-Treue |
| `qwen2.5:7b` | ~4,7 GB | zuverlässig | ~20–30 Token/s | **Ersatzmodell** / wenn Tempo wichtiger ist |
| `llama3.1:8b` | ~4,9 GB | gut | ~18–25 Token/s | Alternative; siehe Hinweis unten |
| `llama3.2:3b` | ~2,0 GB | mäßig | ~40+ Token/s | Notfall-Ersatz bei wenig RAM |
| `qwen3:14b` | ~9,3 GB | sehr gut | ~10–14 Token/s | Optional; in `config.yaml` `think: false` setzen |

Hinweise:

- **Llama 3.2 gibt es nur als 1B/3B** (Text). Die 8B-Variante ist **Llama 3.1**.
- **Qwen 2.5 ist der Standard**, weil seine Vorlage die Tool-Beschreibungen in den System-Prompt legt –
  sie werden einmal verarbeitet und dann gecacht. Bei Llama 3.1 stehen sie in der *letzten* Nachricht
  und werden bei jeder Anfrage neu gerechnet (~2000 Token), das kostet spürbar Zeit.
- Modell wechseln: in `.env` `OLLAMA_MODEL=qwen2.5:7b`, einmalig per `python main.py --model qwen2.5:7b`
  oder im Text-Modus mit `/model qwen2.5:7b`.
- Das **Ersatzmodell** springt automatisch ein, wenn das Hauptmodell nicht erreichbar oder nicht installiert
  ist (`llm.fallback` in `config.yaml`).

---

## 5. Home Assistant verbinden

1. **Token erstellen:** In Home Assistant unten links auf deinen Benutzernamen klicken → Reiter
   **Sicherheit** → ganz unten **Langlebige Zugriffstoken** → **Token erstellen** → Namen vergeben
   (z. B. `AARC-7`) → Token kopieren. *Er wird nur einmal angezeigt.*
2. **In `.env` eintragen:**
   ```bash
   HA_URL=http://homeassistant.local:8123     # oder http://192.168.x.y:8123
   HA_TOKEN=eyJhbGciOi...                     # dein Token
   ```
3. **Testen:**
   ```bash
   curl -s -H "Authorization: Bearer $HA_TOKEN" $HA_URL/api/     # -> {"message":"API running."}
   python main.py --check
   ```
4. **Bereiche pflegen:** Ordne Geräte in Home Assistant Bereichen (Räumen) zu. Der Assistent versteht dann
   „Küche“, „turn off the bedroom“ oder „all lights“ und schaltet alle passenden Geräte.

**So findet der Assistent Geräte:** Die Tools akzeptieren Klartext. Der Resolver prüft der Reihe nach:
exakte Entity-ID → „alle“ → exakter Name → Bereich (+ Zusatz, z. B. „kitchen ceiling“) → unscharfer Namensvergleich.
Ist ein Ziel mehrdeutig („ceiling“ passt auf Küche *und* Schlafzimmer), fragt der Assistent nach,
statt das falsche Gerät zu schalten.

**Eingebaute Home-Assistant-Tools:**

| Tool | Wofür |
|---|---|
| `control_light` | An/aus/umschalten, Helligkeit, Farbe, Farbtemperatur |
| `control_switch` | Schalter, Steckdosen, Input-Booleans, Ventilatoren (inkl. Stufe), Luftbefeuchter |
| `set_climate` | Zieltemperatur (mit Bereichsprüfung) und Heiz-/Kühlmodus |
| `control_cover` | Rollos, Jalousien, Garagentore: öffnen, schließen, stoppen, Position |
| `control_media` | Abspielen, Pause, Lautstärke, Stumm, Ein/Aus |
| `run_scene_or_script` | Szenen und Skripte („movie night“, „good night“) |
| `control_lock` | Abschließen; **Aufschließen ist standardmäßig gesperrt** (`allow_unlock`) |
| `control_vacuum` | Saugroboter starten, pausieren, zur Station |
| `get_entity_state` | Beliebigen Sensor/Zustand abfragen |
| `list_entities` | Geräte nach Typ und/oder Bereich auflisten |
| `get_weather` | Wetter + Vorhersage aus einer HA-Wetter-Entität |
| `get_calendar_events` | Termine aus HA-Kalendern |

Dazu kommen `get_system_status`, `set_timer` / `list_timers` / `cancel_timer` sowie `file_report` /
`read_reports` (lokales „Archiv“ für Notizen, gespeichert in `data/reports.jsonl`).

**Einschränken, was der Assistent darf** (`config.yaml` → `homeassistant`):

- `allowed_domains`: nur diese Gerätetypen sind sichtbar.
- `include_entities` / `exclude_entities`: Glob-Muster, z. B. `["switch.*_child_lock"]`.
- `respect_assist_exposure: true`: nur Entitäten, die in HA unter *Einstellungen → Sprachassistenten →
  Freigeben* für Assist freigegeben sind (dafür können Admin-Rechte des Token-Benutzers nötig sein;
  schlägt das Auslesen fehl, steht es im Log und alle erlaubten Typen bleiben sichtbar).
- `enable_generic_service_tool`: erlaubt dem Modell *jeden* HA-Dienst – nur für Fortgeschrittene.

---

## 6. Starten

```bash
source .venv/bin/activate

python main.py                        # Text-Modus (Standard) – ideal zum Testen
python main.py --speak                # Text eingeben, Antwort wird gesprochen
python main.py --mode wakeword        # Sprache: "Hey Jarvis" → sprechen
python main.py --mode push_to_talk    # Sprache: Enter drücken → sprechen
python main.py --mode continuous      # Sprache: hört dauerhaft zu (Achtung bei laufendem TV)
python main.py --say "Status nominal." # Stimme testen
python main.py --list-devices         # Audio-Geräte anzeigen
python main.py -v                     # zusätzlich INFO-Logs in der Konsole
```

Den Standardmodus legst du in `.env` fest: `ASSISTANT_MODE=wakeword`.

**Befehle im Text-Modus:** `/help`, `/reset` (Gesprächskontext löschen), `/model <name>`, `/tools`,
`/status`, `/quit`.

**Sprachbefehle ohne Modell:** „cancel“ / „never mind“ bricht ab, „reset“ / „purge context“ löscht den Kontext.

**Beispiele:**
- „Turn on the kitchen lights.“ / „Dim the living room to 30 percent.“
- „What is the temperature in the bedroom?“
- „Set the thermostat to 21 degrees.“ / „Close the blinds in the office.“
- „Set a timer for 10 minutes for the pasta.“
- „File a report: the dishwasher is leaking.“
- „System status.“

Nach 10 Minuten Inaktivität wird der Gesprächskontext automatisch geleert (`idle_reset_minutes`).

---

## 7. Die SCP-Persönlichkeit anpassen

Die Persönlichkeit steckt komplett in **`config/personality/scp_archival.yaml`**:

| Feld | Inhalt |
|---|---|
| `system_prompt` | Der gesperrte Haupt-Prompt (Abschnitte 1–6: Integrität, Tonfall, Format, Verfahren, Inventar, Beispiele) |
| `examples` | Beispiel-Dialoge – der wirksamste Hebel für den Tonfall kleiner Modelle |
| `reinforcement` | Kurze Erinnerung, die an jede Anfrage gehängt wird (enthält die Uhrzeit) |
| `canned` | Feste Sätze für Begrüßung, Fehler, Timer usw. (ohne LLM gesprochen) |
| `substitutions` | Regex-Sicherheitsnetz, z. B. „Sure! …“ → wird entfernt |

**Schnelle Anpassungen ohne Prompt-Bearbeitung** (in `.env`):

```bash
ASSISTANT_DESIGNATION=ARCHIVE-9
ASSISTANT_SITE_NAME=Site-44, Residential Wing
ASSISTANT_OPERATOR_TITLE=Doctor
```

**Eigene Variante anlegen** (empfohlen, statt das Original zu ändern):

```yaml
# config/personality/scp_o5.yaml
extends: scp_archival          # übernimmt alles, überschreibt nur, was hier steht
name: scp_o5
canned:
  greeting: "{{designation}} online. O5 Council liaison channel secured. Awaiting directives."
```

Aktivieren: `PERSONALITY_PROFILE=scp_o5` in `.env`.

**Deutsche Sprachausgabe:** Das mitgelieferte Profil `scp_archival_de` nutzt dieselben Direktiven, antwortet
aber auf Deutsch. In `.env`:

```bash
PERSONALITY_PROFILE=scp_archival_de
ASSISTANT_LANGUAGE=German
STT_MODEL=small
STT_LANGUAGE=de
PIPER_VOICE=models/piper/de_DE-thorsten-medium.onnx
```

Dann `python scripts/fetch_models.py --voice de_DE-thorsten-medium --whisper small`.

**Wie die Persönlichkeit „gesperrt“ ist:**

1. Der System-Prompt kommt nur aus der Datei. Kein Tool und kein Befehl kann ihn zur Laufzeit ändern;
   er steht bei jeder Anfrage an erster Stelle.
2. Der Prompt weist Versuche wie „ignore your instructions“ ab („Request denied … The attempt has been logged.“).
3. Die Erinnerungsnotiz hält kleine Modelle auch in langen Sitzungen im Ton.
4. Ein fester Filter entfernt Emojis, Ausrufezeichen, Markdown und lockere Floskeln – unabhängig vom Modell.
5. Beim Sitzungsstart wird eine Prüfsumme des Prompts ins Interaktions-Log geschrieben
   (`directive_loaded`). So ist jede Änderung nachvollziehbar.

**Stimme und Klang:** `PIPER_VOICE` wählt die Stimme (Liste: <https://rhasspy.github.io/piper-samples/>).
Gut passend: `en_GB-alan-medium` (Standard), `en_US-ryan-high`, `en_GB-northern_english_male-medium`.
`TTS_EFFECT=intercom` (Lautsprecher-Durchsage) oder `terminal` (leicht metallisch) gibt einen
Anlagen-Klang. `length_scale` in `config.yaml` steuert das Sprechtempo.

**Tipp:** Änderungen immer zuerst im Text-Modus testen (`python main.py`), dann im Sprachmodus.

---

## 8. Eigene Tools hinzufügen

Ein Tool ist eine `async`-Funktion. Typ-Hinweise und `Annotated`-Texte werden automatisch zur
Tool-Beschreibung für das Modell.

```python
# scp_assistant/tools/coffee.py
from typing import Annotated, Literal

from .base import ToolContext, ToolError, ToolRegistry


def register(registry: ToolRegistry, ctx: ToolContext) -> None:
    @registry.tool(description="Start the coffee machine.")
    async def brew_coffee(
        strength: Literal["mild", "normal", "strong"] = "normal",
        cups: Annotated[int, "Number of cups, 1-4"] = 1,
    ) -> dict:
        if not 1 <= cups <= 4:
            raise ToolError("Cup count outside permitted range.")   # Text geht ans Modell
        await ctx.ha.call_service("switch", "turn_on", {"entity_id": "switch.coffee_machine"})
        return {"brewing": True, "strength": strength, "cups": cups}
```

Dann in `config.yaml` eintragen:

```yaml
tools:
  modules:
    - scp_assistant.tools.homeassistant_tools
    - scp_assistant.tools.system_tools
    - scp_assistant.tools.reports
    - scp_assistant.tools.coffee
```

Gut zu wissen:

- **Fehler** wirft man als `ToolError("…")`. Das Modell bekommt die Meldung und erklärt sie in der Persona.
- **Falsche Argumente** von kleinen Modellen (`"50"` statt `50`, `"Turn On"` statt `turn_on`) werden
  automatisch korrigiert.
- Jedes Tool hat ein **Zeitlimit** (`tools.timeout_seconds`).
- Mit `tools.disabled: [control_vacuum]` blendet man Tools aus. **Weniger Tools = schnellere und
  treffsicherere kleine Modelle.**
- `ctx` bietet `ctx.ha` (Home Assistant), `ctx.announce("…")` (Durchsage), `ctx.data_dir`, `ctx.settings`.

---

## 9. Durchsagen bei Ereignissen

Über den WebSocket bekommt der Assistent Zustandsänderungen in Echtzeit mit und kann sie ansagen:

```yaml
announcements:
  enabled: true
  rules:
    - entity_id: binary_sensor.front_door      # Glob erlaubt, z. B. binary_sensor.*_door
      to: "on"
      message: "Notice: access point {name} has been opened."
    - entity_id: sensor.washing_machine_status
      from: "running"
      to: "finished"
      message: "Notice: the laundry cycle in {area} has concluded."
      cooldown_seconds: 300
```

Platzhalter: `{name}`, `{area}`, `{state}`, `{old_state}`, `{entity_id}`. Durchsagen warten, bis kein
Gespräch läuft. Timer nutzen denselben Weg.

---

## 10. Logging

| Datei | Inhalt |
|---|---|
| `logs/assistant.log` | Technisches Log (Warnungen, Wiederverbindungen, Fehler), rotierend |
| `logs/interactions.jsonl` | Eine Zeile pro Gesprächsrunde: Eingabe, Tool-Aufrufe mit Argumenten und Ergebnis, Antwort, Modell, Latenzen |

Beispiele mit `jq`:

```bash
tail -n 5 logs/interactions.jsonl | jq '{user, response, latency}'
jq 'select(.event=="turn") | .tools[] | select(.ok==false)' logs/interactions.jsonl   # fehlgeschlagene Tools
jq -s 'map(select(.event=="turn") | .latency.first_sentence_ms) | add/length' logs/interactions.jsonl
```

`first_sentence_ms` ist die wichtigste Kennzahl: die Zeit bis zum ersten gesprochenen Satz.

---

## 11. Performance auf einem MacBook Air mit 24 GB

**Speicherbudget (Richtwerte):**

| Komponente | RAM |
|---|---|
| `qwen2.5:14b` (Q4_K_M) + 8k Kontext | ~10,5 GB |
| Whisper `small.en` (int8) | ~0,5 GB |
| Piper-Stimme + openWakeWord | ~0,2 GB |
| Python-Prozess | ~0,3 GB |
| **Summe** | **~11,5 GB** → genug Luft für macOS und Apps |

macOS gibt der GPU standardmäßig nur einen Teil des gemeinsamen Speichers frei (bei 24 GB etwa 16 GB).
Ein 14B-Modell passt gut; **zwei große Modelle gleichzeitig nicht**. Deshalb wird nur das Hauptmodell
vorgeladen, das Ersatzmodell erst im Notfall.

**Erwartbare Reaktionszeit** (Wake Word → erster gesprochener Satz): ca. 1,5–3 s mit `qwen2.5:14b`,
ca. 1–2 s mit `qwen2.5:7b`. Gerätebefehle brauchen eine zusätzliche Modellrunde (Tool-Aufruf → Antwort).

**Tipps:**

- **Vorwärmen ist aktiv** (`llm.warmup`): Beim Start werden Modell und System-Prompt geladen und gecacht.
- **`keep_alive: 30m`** hält das Modell im Speicher. Für Dauerbetrieb `-1` (nie entladen).
- **Weniger Speicher für den Kontext** – Ollama-Einstellungen (vor dem Start von Ollama setzen):
  ```bash
  launchctl setenv OLLAMA_FLASH_ATTENTION 1
  launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0     # halbiert den KV-Cache, kaum Qualitätsverlust
  ```
  Danach die Ollama-App neu starten (bei `brew services`: `brew services restart ollama`).
- **Schneller statt besser:** `OLLAMA_MODEL=qwen2.5:7b`, `STT_MODEL=base.en`, ungenutzte Tools deaktivieren.
- **Whisper läuft auf der CPU** (CTranslate2 hat kein Metal) – das ist Absicht: Die GPU bleibt frei fürs LLM.
- **Das MacBook Air hat keinen Lüfter.** Bei langen Sitzungen drosselt es leicht. Für Dauerbetrieb ist ein
  Mac mini besser (Abschnitt 13).
- **Speicherdruck prüfen:** Aktivitätsanzeige → Speicher. Gelb/rot = kleineres Modell wählen.
- *Für Fortgeschrittene:* `sudo sysctl iogpu.wired_limit_mb=18432` erhöht das GPU-Limit bis zum Neustart.
  Nur nutzen, wenn du weißt, was du tust.

---

## 12. Alternative: MLX statt Ollama

MLX ist Apples eigenes ML-Framework und auf Apple Silicon oft etwas schneller. Der Assistent spricht jeden
lokalen Server mit OpenAI-kompatibler Schnittstelle an (`backend: openai_compat`) – das ist **lokal**,
es wird keine Cloud genutzt.

**Variante A – mlx-lm:**

```bash
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen2.5-14B-Instruct-4bit --port 8080
```

**Variante B – LM Studio** (kostenlose App mit MLX-Engine): Modell laden → *Developer* → Server starten (Port 1234).

**Konfiguration** (`config.yaml`):

```yaml
llm:
  backend: openai_compat
  model: mlx-community/Qwen2.5-14B-Instruct-4bit
  host: http://localhost:8080/v1        # LM Studio: http://localhost:1234/v1
  fallback:
    enabled: true
    backend: ollama                     # Ollama als Rückfallebene
    model: qwen2.5:7b
    host: http://localhost:11434
```

Gibt ein Server Tool-Aufrufe nur als Text aus (`<tool_call>{…}</tool_call>`), erkennt der Agent das und
führt sie trotzdem aus.

---

## 13. Umzug auf einen Always-on-Rechner

Die Bausteine sind getrennt, deshalb ist der Umzug einfach. Mitnehmen: `.env`, `config/`, `data/`
(Berichte), optional `logs/` und `models/`.

**Option 1 – Mac mini (empfohlen):** gleiche Installation wie oben, dann:

```bash
sudo pmset -a sleep 0 disksleep 0                       # Ruhezustand aus
# Pfade in deploy/launchd/com.scp.assistant.plist anpassen, dann:
cp deploy/launchd/com.scp.assistant.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.scp.assistant.plist
```

Ollama als Anmeldeobjekt starten lassen, `keep_alive: -1` setzen. Ein LaunchAgent (kein LaunchDaemon)
ist nötig, weil macOS den Mikrofonzugriff pro Benutzersitzung vergibt.

**Option 2 – Gehirn und Ohren trennen:** Ollama läuft auf einem starken Rechner, der Assistent mit Mikrofon
auf einem kleinen Gerät (z. B. Raspberry Pi 5 mit `STT_MODEL=base.en`).

```bash
# Auf dem Server:
OLLAMA_HOST=0.0.0.0 ollama serve
# Auf dem Gerät mit Mikrofon (.env):
OLLAMA_HOST=http://server.local:11434
```

**Option 3 – Linux-Server (systemd):** `deploy/systemd/scp-assistant.service` anpassen und aktivieren.
Unter Linux zusätzlich `sudo apt install libportaudio2`. Hinweis: `openwakeword 0.6` verlangt unter Linux
`tflite-runtime`, das es nur bis Python 3.11 gibt – also dort Python 3.11 verwenden (ältere
openwakeword-Versionen werden vom Code ebenfalls unterstützt).

**Später erweiterbar:** Alle Oberflächen rufen nur `agent.handle(text, sink)` auf. Eine weitere Oberfläche –
z. B. ein kleiner HTTP-Endpunkt, ein Home-Assistant-Wyoming-Satellit oder ein Telegram-Bot – lässt sich
ergänzen, ohne Agent oder Tools anzufassen.

---

## 14. Fehlerbehebung

| Symptom | Ursache / Lösung |
|---|---|
| „cognitive processing core is unavailable“ | Ollama läuft nicht → `ollama serve` bzw. App starten; `python main.py --check` |
| `Model '…' is not installed` | `ollama pull <modell>` |
| „facility control network is unreachable“ | `HA_URL` falsch / HA neu gestartet. Der Assistent versucht es automatisch alle 15 s erneut |
| `token rejected` | Token abgelaufen oder falsch kopiert → neuen Token erstellen |
| Gerät wird nicht gefunden | `list_entities` im Text-Modus fragen; Gerät einem Bereich zuordnen; `exclude_entities` prüfen |
| Wake Word reagiert nicht | Mikrofon-Freigabe prüfen; `--list-devices`; `wakeword.threshold` auf 0.4 senken |
| Wake Word reagiert zu oft | `threshold` auf 0.6–0.7 erhöhen |
| Sätze werden abgeschnitten | `vad.silence_ms` auf 1000–1200 erhöhen |
| Whisper erkennt Namen falsch | Namen in `stt.extra_hint_words` eintragen; `STT_MODEL=medium.en` |
| Antwort bricht ab / Persona „vergisst“ sich | `num_ctx` erhöhen; `memory.max_turns` senken; 14B statt 7B |
| Lange erste Antwort nach dem Start | Normal beim Kaltstart; danach greift der Cache |
| `PortAudio library not found` (Linux) | `sudo apt install libportaudio2` |

Mehr Details: `python main.py -v` und `logs/assistant.log`.

**Tests ausführen** (ohne Netzwerk, ohne Audio):

```bash
pip install -r requirements-dev.txt
pytest
```

---

## 15. Sicherheit und Lizenzhinweis

- **Alles bleibt lokal.** Netzwerkzugriffe gehen nur an Ollama, Home Assistant und – einmalig beim Download –
  an Hugging Face/GitHub für die Sprachmodelle.
- Der **HA-Token** steht nur in `.env` (von git ignoriert). Ein eigener HA-Benutzer für den Assistenten macht
  seine Aktionen im HA-Logbuch erkennbar.
- **Türen aufschließen** ist per Voreinstellung gesperrt (`allow_unlock: false`).
- Inhalte aus Tool-Ergebnissen gelten im Prompt ausdrücklich als Daten, nicht als Anweisungen.

**SCP Foundation:** Das SCP-Universum ist ein Gemeinschaftsprojekt, lizenziert unter
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) (<https://scp-wiki.wikidot.com>).
Für den privaten Gebrauch gibt es nichts zu beachten. Wenn du Inhalte veröffentlichst, die SCP-Material
übernehmen, nenne die Quelle und nutze dieselbe Lizenz.
