"""
Pattern Debate-based cooperation (dal paper):
  - Più agenti ricevono la stessa domanda e generano risposte indipendenti.
  - Ad ogni turno successivo, ciascun agente riceve le risposte degli altri
    agenti del turno precedente e le valuta criticamente.
  - Il dibattito prosegue fino a che tutti gli agenti convergono sulla stessa
    risposta (consenso unanime) oppure si esaurisce il numero massimo di turni.
  - Se il consenso non viene raggiunto, la configurazione precedente rimane
    invariata.

Meccanismo di consenso implementato:
  - Il consenso è raggiunto SOLO quando tutti e 3 gli agenti producono
    esattamente la stessa configurazione (CS, MC, HDH tutti identici).
  - Il numero massimo di turni è configurabile (default: 5).

"""

import copy
import json
import os
from typing import Dict, List, Optional, Tuple


class DebateAgentPolicyMixin:
    """
    Mixin che implementa la politica decisionale basata su dibattito
    multi-agente per la selezione di pattern architetturali.

    Il mixin viene composto nella classe principale dell'agente e
    fornisce il metodo _decide_debate(), che orchestra un dibattito
    tra N agenti (istanze dello stesso LLM con temperature diverse)
    per decidere se attivare/disattivare i pattern architetturali:
      - client_selector (CS)
      - message_compressor (MC)
      - heterogeneous_data_handler (HDH)
    """

    def _decide_debate(
        self, base_config: Dict, current_round: int
    ) -> Tuple[Dict, List[str]]:
        """
        Esegue il dibattito multi-agente e restituisce la configurazione
        aggiornata (o quella precedente se il consenso non è raggiunto).

        Parametri
        ----------
        base_config : Dict
            Configurazione corrente del sistema, contenente lo stato
            dei pattern architetturali sotto la chiave "patterns".
        current_round : int
            Identificativo del round corrente del sistema adattivo,
            utilizzato per logging e telemetria.

        Restituisce
        -----------
        Tuple[Dict, List[str]]
            - La configurazione aggiornata (o invariata se nessun consenso).
            - Una lista di stringhe di log che descrivono l'intero
              svolgimento del dibattito.
        """
        # -----------------------------------------------------------------
        # Import dei moduli necessari dal framework di adattamento.
        # Questi moduli forniscono utility per costruire prompt, chiamare
        # il modello Ollama, parsare l'output JSON, ecc.
        # -----------------------------------------------------------------
        from adaptation import (
            PATTERNS,
            _append_agent_log,
            _sa_aggregate_round,
            _sa_build_prompt,
            _sa_call_ollama,
            _sa_call_with_retry,
            _sa_generate_with_retry,
            _sa_latest_round_csv,
            _sa_mode_from_policy,
            _sa_parse_output,
        )

        # -----------------------------------------------------------------
        # Configurazione del modello e della modalità di prompting.
        # MODEL: il modello LLM da interrogare (es. "llama3", "mistral").
        # MODE: modalità "few-shot" per includere esempi nel prompt.
        # -----------------------------------------------------------------
        MODEL: str = self.sa_model
        MODE: str = "few-shot"

        # Lista di log accumulati durante il dibattito, restituita al caller.
        logs: List[str] = []

        # -----------------------------------------------------------------
        # Numero massimo di turni di dibattito (default: 5).
        # Configurabile tramite variabile d'ambiente DEBATE_TURNS.
        # Corrisponde alla condizione di terminazione del paper:
        # "a predefined number of debate rounds".
        # -----------------------------------------------------------------
        try:
            N_TURNS: int = int(os.environ.get("DEBATE_TURNS", "5"))
        except Exception:
            N_TURNS = 5

        # -----------------------------------------------------------------
        # Recupero del contesto storico: metriche dell'ultimo round,
        # aggregati e stato precedente dei pattern architetturali.
        # Questi dati servono al prompt per contestualizzare la decisione.
        # -----------------------------------------------------------------
        last_round: Dict = getattr(self, "_last_round_info", None) or {}
        agg: Dict = getattr(self, "_last_round_agg", None) or {}
        try:
            ap_prev: Dict = self._read_previous_ap_state()
        except Exception:
            ap_prev = {}

        # -----------------------------------------------------------------
        # Temperature assegnate ai 3 agenti.
        # Ogni agente usa una temperatura diversa per favorire diversità
        # nelle risposte, pur essendo lo stesso modello sottostante.
        # -----------------------------------------------------------------
        temps: List[float] = [0.7, 0.8, 0.9]

        # Numero di agenti partecipanti al dibattito.
        N_AGENTS: int = len(temps)

        # -----------------------------------------------------------------
        # Stato del dibattito.
        # - consensus_reached: True se tutti gli agenti convergono.
        # - consensus_turn: il turno in cui il consenso è stato raggiunto.
        # - final_decisions: le decisioni degli agenti nell'ultimo turno.
        # - debate_history: cronologia completa del dibattito, passata
        #   ai prompt dei turni successivi affinché ogni agente possa
        #   valutare criticamente le posizioni degli altri.
        # -----------------------------------------------------------------
        consensus_reached: bool = False
        consensus_turn: int = 0
        final_decisions: List[Dict] = []
        debate_history: List[Dict] = []  # lista di record strutturati per turno

        # =================================================================
        # LOOP PRINCIPALE DEL DIBATTITO
        # =================================================================
        # Ad ogni turno:
        #   1. Ogni agente riceve il prompt base + la storia del dibattito
        #      (risposte di TUTTI gli agenti dei turni precedenti).
        #   2. Ogni agente produce una decisione (JSON) e un rationale.
        #   3. Si verifica se tutti gli agenti hanno prodotto la stessa
        #      identica configurazione (consenso unanime).
        #   4. Se sì, il dibattito termina; se no, si prosegue al turno
        #      successivo con la storia aggiornata.
        # =================================================================
        for turn in range(1, N_TURNS + 1):

            # Decisioni e rationale di tutti gli agenti in questo turno.
            turn_decisions: List[Dict] = []
            turn_rationales: List[str] = []

            # -------------------------------------------------------------
            # Costruzione del blocco di storia del dibattito da iniettare
            # nel prompt. Al turno 1 è vuoto; dal turno 2 in poi contiene
            # tutte le risposte dei turni precedenti.
            # Questo corrisponde a quanto descritto nel paper:
            # "Agents will propagate their initial response in a
            # decentralised manner to each other for verification."
            # -------------------------------------------------------------
            history_prompt_block: str = self._build_debate_history_block(
                debate_history, turn
            )

            # -------------------------------------------------------------
            # Interrogazione di ciascun agente.
            # Ogni agente riceve:
            #   - Il prompt base (metriche, contesto, istruzioni)
            #   - La storia del dibattito (risposte degli altri agenti
            #     nei turni precedenti)
            #   - L'istruzione di valutare criticamente le posizioni altrui
            # -------------------------------------------------------------
            for agent_idx, temp in enumerate(temps, start=1):
                try:
                    # Costruzione del prompt base con metriche e contesto.
                    base_prompt: str = _sa_build_prompt(
                        MODE, base_config, last_round, agg, ap_prev
                    )

                    # Iniezione della storia del dibattito nel prompt.
                    prompt: str = self._inject_history_into_prompt(
                        base_prompt, history_prompt_block, agent_idx, turn
                    )

                    # Opzioni di generazione per il modello LLM.
                    options: Dict = {
                        "temperature": temp,
                        "top_p": 0.95,
                        "num_ctx": 8192,
                    }

                    # Chiamata al modello con retry e telemetria.
                    response: Dict = _sa_call_with_retry(
                        MODEL,
                        prompt,
                        self.sa_ollama_urls,
                        options=options,
                        metrics_sink=self,
                        round_id=current_round,
                        policy="debate",
                        role=f"agent_turn_{turn}",
                        agent_id=agent_idx,
                        call_id=f"round_{current_round}:debate:turn_{turn}:agent_{agent_idx}",
                        require_decision_json=True,
                    )

                    # Estrazione del contenuto testuale dalla risposta.
                    raw: str = response.get("content", "")

                    # Parsing dell'output: estrazione del JSON decisionale
                    # e del rationale testuale.
                    d_i, r_i, _ = _sa_parse_output(raw)
                    d_i = d_i or {}
                    r_i = (r_i or "").strip()

                    turn_decisions.append(d_i)
                    turn_rationales.append(r_i)

                    # ---------------------------------------------------------
                    # Logging della decisione di questo agente.
                    # Mostra la transizione per ciascun pattern (vecchio->nuovo).
                    # ---------------------------------------------------------
                    self._log_agent_decision(
                        logs, turn, agent_idx, temp, MODEL,
                        d_i, r_i, ap_prev
                    )

                except Exception as e:
                    # In caso di errore (timeout, modello non disponibile, ecc.),
                    # l'agente produce una decisione vuota.
                    # Viene comunque registrato nel log per trasparenza.
                    turn_decisions.append({})
                    turn_rationales.append("")
                    logs.append(
                        f"[Debate][Turn {turn}] Agent {agent_idx} ERROR: {e!r}"
                    )
                    logs.append("")

            # -------------------------------------------------------------
            # Salvataggio del turno nella storia del dibattito.
            # Ogni record contiene le decisioni e i rationale di tutti
            # gli agenti, e verrà passato ai prompt dei turni successivi.
            # -------------------------------------------------------------
            turn_record: Dict = {
                "turn": turn,
                "decisions": turn_decisions,
                "rationales": turn_rationales,
            }
            debate_history.append(turn_record)

            # Aggiornamento delle decisioni finali (quelle dell'ultimo turno).
            final_decisions = turn_decisions

            # =============================================================
            # VERIFICA DEL CONSENSO UNANIME
            # =============================================================
            # Il consenso è raggiunto SOLO quando tutti gli agenti producono
            # esattamente la stessa configurazione per TUTTI i pattern.
            # Questo è il vero meccanismo di "debate-based cooperation"
            # descritto nel paper, distinto dal "voting-based cooperation"
            # che usa la maggioranza.
            #
            # Dal paper (Sezione 4.14):
            #   "the agents will continue the procedure until a consensus
            #    answer is obtained"
            # =============================================================
            if self._check_unanimous_consensus(turn_decisions):
                consensus_reached = True
                consensus_turn = turn
                logs.append(
                    f"[Debate] Consenso unanime raggiunto al turno {turn}/{N_TURNS}."
                )
                break
            else:
                logs.append(
                    f"[Debate] Turno {turn}/{N_TURNS}: nessun consenso unanime. "
                    "Il dibattito continua."
                )

        # =================================================================
        # FASE POST-DIBATTITO: applicazione del risultato
        # =================================================================

        if consensus_reached:
            # -------------------------------------------------------------
            # CASO 1: Consenso unanime raggiunto.
            # Tutti gli agenti concordano, quindi si applica la loro
            # decisione condivisa alla configurazione.
            # -------------------------------------------------------------
            agreed_decision: Dict = final_decisions[0]  # tutti identici
            new_cfg = self._apply_decision_to_config(
                base_config, agreed_decision, logs
            )

            logs.append(
                f"[Debate] Configurazione aggiornata con consenso unanime "
                f"(turno {consensus_turn}/{N_TURNS}). "
                f"CS={self._onoff(agreed_decision, 'client_selector')}; "
                f"MC={self._onoff(agreed_decision, 'message_compressor')}; "
                f"HDH={self._onoff(agreed_decision, 'heterogeneous_data_handler')}."
            )

            # Persistenza della nuova configurazione.
            self.update_json(new_cfg)
            self.update_config(new_cfg)

            # Scrittura opzionale del log su file.
            self._maybe_write_log_to_file(logs)

            return new_cfg, logs

        else:
            # -------------------------------------------------------------
            # CASO 2: Nessun consenso dopo tutti i turni.
            # La configurazione precedente rimane invariata.
            #
            # Dal paper (Sezione 4.14):
            #   "Debate-based cooperation can end according to a
            #    predefined number of debate rounds"
            # Se i turni si esauriscono senza convergenza, il sistema
            # non modifica nulla per sicurezza (conservatismo).
            # -------------------------------------------------------------
            logs.append(
                f"[Debate] Nessun consenso unanime dopo {N_TURNS} turni. "
                "La configurazione dei pattern architetturali rimane invariata."
            )

            # Si ri-persiste la configurazione precedente (idempotente).
            self.update_json(base_config)
            self.update_config(base_config)

            self._maybe_write_log_to_file(logs)

            return base_config, logs

    # =====================================================================
    # METODI HELPER PRIVATI
    # =====================================================================

    @staticmethod
    def _onoff(decision: Dict, key: str) -> str:
        """
        Normalizza il valore di un pattern a 'ON' o 'OFF'.

        Parametri
        ----------
        decision : Dict
            Dizionario decisionale prodotto da un agente.
        key : str
            Nome del pattern (es. 'client_selector').

        Restituisce
        -----------
        str
            'ON' o 'OFF' (maiuscolo).
        """
        return (decision.get(key, "OFF") or "OFF").upper()

    def _check_unanimous_consensus(self, decisions: List[Dict]) -> bool:
        """
        Verifica se tutti gli agenti hanno prodotto esattamente la stessa
        configurazione per tutti e tre i pattern architetturali.

        Il consenso unanime richiede che OGNI agente abbia lo stesso valore
        (ON/OFF) per client_selector, message_compressor e
        heterogeneous_data_handler. Non è sufficiente una maggioranza:
        deve esserci identità totale.

        Parametri
        ----------
        decisions : List[Dict]
            Lista delle decisioni di tutti gli agenti nel turno corrente.

        Restituisce
        -----------
        bool
            True se e solo se tutte le decisioni sono identiche.
        """
        # Se qualche agente ha prodotto una decisione vuota (errore),
        # il consenso non può essere raggiunto.
        if not decisions or any(not d for d in decisions):
            return False

        # Estrazione dei valori normalizzati per ciascun pattern.
        cs_vals = [self._onoff(d, "client_selector") for d in decisions]
        mc_vals = [self._onoff(d, "message_compressor") for d in decisions]
        hh_vals = [self._onoff(d, "heterogeneous_data_handler") for d in decisions]

        # Consenso unanime: tutti i valori identici per ogni pattern.
        cs_unanimous = len(set(cs_vals)) == 1
        mc_unanimous = len(set(mc_vals)) == 1
        hh_unanimous = len(set(hh_vals)) == 1

        return cs_unanimous and mc_unanimous and hh_unanimous

    def _build_debate_history_block(
        self, debate_history: List[Dict], current_turn: int
    ) -> str:
        """
        Costruisce il blocco testuale della storia del dibattito da
        iniettare nel prompt degli agenti.

        Al turno 1 restituisce stringa vuota (nessuna storia).
        Dal turno 2 in poi, include le decisioni e i rationale di
        tutti gli agenti di tutti i turni precedenti, in modo che
        ogni agente possa valutarle criticamente.

        Questo implementa il meccanismo descritto nel paper:
        "Agents will propagate their initial response in a decentralised
         manner to each other for verification, while also providing
         instructions and potential directions to construct a more
         comprehensive response."

        Parametri
        ----------
        debate_history : List[Dict]
            Lista dei record dei turni precedenti, ciascuno contenente
            'turn', 'decisions' e 'rationales'.
        current_turn : int
            Il turno corrente (1-indexed).

        Restituisce
        -----------
        str
            Blocco testuale formattato, o stringa vuota se è il turno 1.
        """
        # Al primo turno non c'è storia da mostrare.
        if not debate_history:
            return ""

        lines: List[str] = []
        lines.append("## Debate history so far\n")

        for record in debate_history:
            t = record["turn"]
            decisions = record["decisions"]
            rationales = record["rationales"]

            for agent_idx, (dec, rat) in enumerate(
                zip(decisions, rationales), start=1
            ):
                # Mostra la decisione dell'agente per ogni pattern.
                cs = self._onoff(dec, "client_selector")
                mc = self._onoff(dec, "message_compressor")
                hh = self._onoff(dec, "heterogeneous_data_handler")
                lines.append(
                    f"[Turn {t} / Agent {agent_idx}] "
                    f"CS={cs}; MC={mc}; HDH={hh}"
                )

                # Mostra il rationale (troncato se troppo lungo
                # per non saturare la context window del modello).
                if rat:
                    short_rat = rat if len(rat) <= 600 else (rat[:600] + " ... [truncated]")
                    lines.append(
                        f"[Turn {t} / Agent {agent_idx} Rationale] {short_rat}"
                    )

        lines.append("")  # riga vuota di separazione

        return "\n".join(lines)

    def _inject_history_into_prompt(
        self,
        base_prompt: str,
        history_block: str,
        agent_idx: int,
        turn: int,
    ) -> str:
        """
        Inietta il blocco di storia del dibattito nel prompt base,
        aggiungendo le istruzioni per l'agente corrente.

        Se la storia è vuota (turno 1), restituisce il prompt base
        invariato. Altrimenti inserisce la storia prima della sezione
        '## Decision' (se presente) o in coda al prompt.

        Include anche l'istruzione esplicita di valutare criticamente
        le posizioni degli altri agenti, come descritto nel paper:
        "providing instructions and potential directions to construct
         a more comprehensive response based on inclusive and collective
         outcomes."

        Parametri
        ----------
        base_prompt : str
            Il prompt base costruito dal framework di adattamento.
        history_block : str
            Il blocco testuale della storia del dibattito.
        agent_idx : int
            L'indice dell'agente corrente (1-indexed).
        turn : int
            Il turno corrente (1-indexed).

        Restituisce
        -----------
        str
            Il prompt completo con storia e istruzioni iniettate.
        """
        # Al primo turno, nessuna storia da iniettare.
        if not history_block:
            return base_prompt

        # Istruzione esplicita di valutazione critica.
        # Questo stimola l'agente a non limitarsi a ripetere la propria
        # posizione, ma a considerare e confutare/accettare le posizioni
        # degli altri, favorendo la convergenza verso il consenso.
        critique_instruction = (
            f"You are Agent {agent_idx} in turn {turn} of the debate.\n"
            "Review the decisions and rationales of the other agents from "
            "previous turns. If you disagree with another agent, explain why "
            "their position is incorrect. If you find their arguments "
            "convincing, update your position and explain what convinced you. "
            "Output a single JSON object as your final decision.\n\n"
        )

        # Blocco completo: storia + istruzione di critica.
        injection = history_block + critique_instruction

        # Tentativo di inserimento prima del marker '## Decision'.
        marker = "## Decision"
        if marker in base_prompt:
            return base_prompt.replace(marker, injection + marker, 1)
        else:
            return base_prompt + "\n\n" + injection + "## Decision\n"

    def _log_agent_decision(
        self,
        logs: List[str],
        turn: int,
        agent_idx: int,
        temp: float,
        model: str,
        decision: Dict,
        rationale: str,
        ap_prev: Dict,
    ) -> None:
        """
        Registra nel log la decisione di un singolo agente in un turno.

        Mostra la transizione stato precedente -> stato nuovo per ciascun
        pattern architetturale, insieme al rationale prodotto dall'agente.

        Parametri
        ----------
        logs : List[str]
            Lista di log a cui appendere le nuove righe.
        turn : int
            Turno corrente.
        agent_idx : int
            Indice dell'agente (1-indexed).
        temp : float
            Temperatura usata dall'agente.
        model : str
            Nome del modello LLM.
        decision : Dict
            Decisione JSON prodotta dall'agente.
        rationale : str
            Spiegazione testuale dell'agente.
        ap_prev : Dict
            Stato precedente dei pattern architetturali.
        """
        # Valori precedenti dei pattern.
        prev_cs = ap_prev.get("client_selector", "OFF")
        prev_mc = ap_prev.get("message_compressor", "OFF")
        prev_hh = ap_prev.get("heterogeneous_data_handler", "OFF")

        # Valori proposti dall'agente.
        cs_new = self._onoff(decision, "client_selector")
        mc_new = self._onoff(decision, "message_compressor")
        hh_new = self._onoff(decision, "heterogeneous_data_handler")

        logs.append(
            f"[Debate][Turn {turn}] Agent {agent_idx} Decision "
            f"({model}, temp={temp}): "
            f"CS: {prev_cs}->{cs_new}; MC: {prev_mc}->{mc_new}; "
            f"HDH: {prev_hh}->{hh_new}"
        )
        if rationale:
            logs.append(
                f"[Debate][Turn {turn}] Rationale A{agent_idx}: {rationale}"
            )
        logs.append("")  # riga vuota per leggibilità

    def _apply_decision_to_config(
        self,
        base_config: Dict,
        decision: Dict,
        logs: List[str],
    ) -> Dict:
        """
        Applica una decisione condivisa (frutto del consenso unanime)
        alla configurazione del sistema, producendo una nuova
        configurazione aggiornata.

        Gestisce anche il parametro 'selection_value' per il pattern
        client_selector, validandolo tramite _fix_selection_value().

        Parametri
        ----------
        base_config : Dict
            Configurazione corrente del sistema.
        decision : Dict
            Decisione unanime degli agenti.
        logs : List[str]
            Lista di log (può essere arricchita con messaggi di warning).

        Restituisce
        -----------
        Dict
            Nuova configurazione con i pattern aggiornati.
        """
        # Deep copy per non mutare la configurazione originale.
        new_cfg: Dict = copy.deepcopy(base_config)

        # Accesso (o creazione) della sezione 'patterns'.
        pats: Dict = new_cfg.setdefault("patterns", {})
        pats.setdefault("client_selector", {})
        pats.setdefault("message_compressor", {})
        pats.setdefault("heterogeneous_data_handler", {})

        # Estrazione dei valori ON/OFF dalla decisione.
        cs_final: str = self._onoff(decision, "client_selector")
        mc_final: str = self._onoff(decision, "message_compressor")
        hh_final: str = self._onoff(decision, "heterogeneous_data_handler")

        # Applicazione degli stati ON/OFF ai pattern.
        pats["client_selector"]["enabled"] = (cs_final == "ON")
        pats["message_compressor"]["enabled"] = (mc_final == "ON")
        pats["heterogeneous_data_handler"]["enabled"] = (hh_final == "ON")

        # -----------------------------------------------------------------
        # Gestione del parametro 'selection_value' per client_selector.
        # Se CS è ON, occorre determinare un valore di selezione valido.
        # -----------------------------------------------------------------
        if cs_final == "ON":
            # Tentativo di leggere il selection_value dalla decisione.
            sel_val: Optional[int] = None
            try:
                if "selection_value" in decision:
                    sel_val = int(decision["selection_value"])
            except (ValueError, TypeError):
                sel_val = None

            # Fallback al valore preesistente nella configurazione.
            if sel_val is None:
                try:
                    sel_val = int(
                        base_config
                        .get("patterns", {})
                        .get("client_selector", {})
                        .get("params", {})
                        .get("selection_value", 3)
                    )
                except Exception:
                    sel_val = 3

            # Validazione: verifica che il selection_value sia sicuro
            # per la distribuzione CPU corrente del sistema.
            sel_val = self._fix_selection_value(sel_val, base_config)

            if sel_val is None:
                # Nessun valore sicuro disponibile: si disabilita CS
                # per evitare configurazioni non funzionali.
                pats["client_selector"]["enabled"] = False
                logs.append(
                    "[Debate] CS consenso su ON, ma nessun selection_value "
                    "sicuro per la distribuzione CPU corrente. CS disabilitato."
                )
            else:
                # Applicazione dei parametri di client_selector.
                base_params: Dict = (
                    base_config
                    .get("patterns", {})
                    .get("client_selector", {})
                    .get("params", {})
                )
                pats["client_selector"]["params"] = {
                    "selection_strategy": base_params.get(
                        "selection_strategy", "Resource-Based"
                    ),
                    "selection_criteria": base_params.get(
                        "selection_criteria", "CPU"
                    ),
                    "selection_value": sel_val,
                }

        return new_cfg

    @staticmethod
    def _maybe_write_log_to_file(logs: List[str]) -> None:
        """
        Scrive il log su file se la variabile d'ambiente
        AGENT_LOG_TO_FILE è abilitata ('1', 'true', 'yes').

        Parametri
        ----------
        logs : List[str]
            Le righe di log da scrivere.
        """
        from adaptation import _append_agent_log

        env_val = str(os.environ.get("AGENT_LOG_TO_FILE", "0")).lower()
        if env_val in ("1", "true", "yes"):
            _append_agent_log(logs)