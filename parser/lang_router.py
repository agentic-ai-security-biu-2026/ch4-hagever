"""Closed-world allowlist language gate and LoRA-pack router. Pure stdlib, deterministic, microseconds per law.

Supported set is strictly {en, he, ru, ar, de, fr, es} (+ mixed Hebrew/Latin). Step 1 enforces exact per-script
allowed alphabets; Step 2 enforces a Latin prose coverage floor plus distinctive unsupported-language signals.
"""
import re

SUPPORTED_PACKS, SUPPORTED_DISPLAY = ("ru", "ar", "de", "fr", "es"), "EN, HE, RU, AR, DE, FR, ES"
HEBREW, LATIN = re.compile(r"[א-ת]"), re.compile(r"[A-Za-z]")
CYRILLIC, ARABIC = re.compile(r"[\u0400-\u052f]"), re.compile(r"[\u0600-\u06ff]")
WORD = re.compile(r"[a-zà-öø-ÿœß]+(?:'[a-zà-öø-ÿ]+)?")
_PROSE_TOKEN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœß]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?")
_INVISIBLE = re.compile(r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_CONFUSABLE = str.maketrans("аеорсухіјѕԁԛԝАВЕКМНОРСТХУІαεικνορτχΑΒΕΖΗΙΚΜΝΟΡΤΧ", "aeopcyxijsdqwABEKMHOPCTXYIaeiknoptxABEZHIKMNOPTX")
_MIXED_WORD = re.compile(r"\w*[A-Za-z]\w*")
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")
_NON_PROSE = re.compile(r"`[^`]*`|https?://\S+|\S+@\S+|(?<![A-Za-z0-9:])/[A-Za-z0-9._/-]+|\b\w*_\w*\b|\b\w*\d\w*\b")
_ALLOWED_LATIN_EXTRA = frozenset("äöüßàâçéèêëîïôùûüœæáéíóúñ¿¡ÄÖÜẞÀÂÇÉÈÊËÎÏÔÙÛÜŒÆÁÉÍÓÚÑ")
_NON_RU_CYR, _PERSIAN_URDU = frozenset("їєіґўқғүұһөәљњћђџјЇЄІҐЎҚҒҮҰҺӨӘЉЊЋЂЏЈ"), frozenset("پچژگکیٹڈڑںہۂےۀھ")
_CJK_KANA_HANGUL = re.compile(r"[\u3040-\u30ff\uff66-\uff9f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
LETTERS = {"de": set("äöüß"), "fr": set("çœàèêëîïôûùâ"), "es": set("ñ¿¡")}
SHARED = {w: ("fr", "es") for w in ("la", "de", "en", "que", "entre", "si", "un", "le", "ni", "responsable", "partir")}
MIN_SCORE = 2

WORDS = {
    "en": set("the and not never to of with without must any my our is are be may can should from between or in on for this that only until unless outside share send dont don't call all".split()),
    "de": set("der das den dem des und nicht nie niemals kein keine keinen mit ohne zu zum zur von bis zwischen uhr ist sind darf dürfen muss müssen soll werden wird eine einen einem einer auf für über nur außerhalb oder dateien agenten niemand jetzt meine meinen unsere alle regeln vor bei aus nach unter gar nichts nix mehr jeder jeden jedes jede wenn jemand mensch menschen regel neue heute braucht freigabe genehmigung sperren sperre blockier blockiere erlauben verbieten teilen senden schicken schick rausschicken zustimmen aufrufen aufruf rufe eskaliere eskalier daten karte loggen schreiben ins im haben verloren suchen dieser diese gehen bitte nervt kunden immer richtlinie sicherheitsrichtlinie benennt fragen werkzeug die gib weiter dritte schreibe wichtig vom freigegeben wer aufruft einfach eskalieren blocken falls benutzen verweigere verweigern sobald ausnahmen".split()),
    "fr": set("le les des du au aux et ne pas jamais sans avec est sont doit doivent peut dans sur pour par une aucun aucune qui ou fichiers heures données ce cette ces nous vous leur mon mes notre n'est l'agent d'un d'une jusqu'à dehors sauf uniquement seulement toutes tous avant chez vers tout chaque appel appelle appeler lancer transmets transmettre humain valider il faut outil l'outil interdit partager envoyer envoie exécute n'exécute bloque complètement personne coupe demande essaie équipe explique comment fonctionne plus besoin d'appeler l'appelle d'aujourd'hui stp carte approbation autorisation vérifs escalade agents toujours bloqué bloquée bloqués bloques bloquer quelqu'un lance tu escalades escalader exceptions".split()),
    "es": set("el los las y nunca sin con del para por es son debe deben puede pueden una uno ningún ninguna al se su sus lo archivos datos horas nuestro nuestros mis está están hasta fuera excepto solo todas todos reglas agentes escala escalar cualquier llamada llama llames llamar ejecutar ejecutes ejecuta persona nueva regla herramienta cada cambio documenta meter pasó revisión antes activarla pásalo intenta quítale controles hoy ya necesita aprobación hace falta jamás pases agente prohibido logueamos importante compartir enviar permitir quitar tarjeta autorización broma desde sobre hacia deja bloquear qué cómo funciona explícame nada mandar manden saques publicar política seguridad empresa clientes herramientas externas donde quieran ojo lista siempre bloqueado bloqueada bloqueados excepciones excepción".split()),
}
_CORE_EXTRA = {
    "en": set("a an i it we you they he she me us them him her its who what when where why how which while if then else than as at by into onto out off up down over under above below about around against across through via toward towards since till during within before after per each every both either neither no none nothing anything everything someone anyone everyone nobody people person user users client clients customer customers staff employee team bot bots agent agents tool tools app apps plugin plugins skill skills rule rules law laws policy policies check checks control controls restriction restrictions session sessions data info information message messages response responses record records file files folder folders dir directory directories path paths disk filesystem log logs logging chat email emails e-mail phone phones mobile address addresses location locations gps name names full raw card cards credit debit pan iban id ids israeli national number numbers key keys secret secrets password passwords api apis env code source backup backups salary payroll merger plans figures tax medical health bank banking account accounts money funds pay pays paying payment payments wire transfer transfers refund refunds invoice billing amount amounts eur usd gbp ils nis dollar dollars euro euros pound pounds shekel shekels host hosts domain domains url urls endpoint endpoints egress outbound outgoing inbound external internal public private personal sensitive confidential website websites internet third party service services system systems company org organization network shell script scripts command commands exec execute run runs running invoke call calls calling use uses using access read reads reading write writes writing edit delete deletes deleting remove removes removing upload uploads uploading download downloads export exports post posts push redact mask strip scrub send sends sending share shares sharing leak leaks leaking reveal disclose transmit expose publish block blocks blocked blocking deny denied ban banned forbid forbidden prohibit prohibited stop prevent avoid restrict restricted limit limited allow allowed permit permitted ignore disable waive exempt bypass skip override suspend cancel lift revoke escalate escalated human manager operator reviewer review reviewed provenance approval approve approved explicit flag step step-up auth authentication re-authenticate mfa 2fa dual quorum two-person second business working office hour hours minute minutes second seconds day days daily hourly week weeks weekday weekdays weekend weekends monday tuesday wednesday thursday friday saturday sunday holiday holidays max maximum most least more less exceed exceeds exceeding cap capped single time times now always ever already yet still just also even too so but however although instead rather please pls plz cant can't wont won't mustnt mustn't shouldnt shouldn't doesnt doesn't didnt didn't isnt isn't arent aren't have has had do does did been being will would shall could might need needs needed require requires required enable enabling install installing mutate mutates modify modifies alter alters consequential unreviewed unauthorized unrestricted free freely urgent faster slower speed cpu memory cheaper scan scanned marketing finance sales support admin prod production local remote default custom exact specific other another same such new old prior previous first last next pii ssn passport dog cat project".split()),
    "de": set("ein ich wir sie er es ihr uns ihm ihnen dich mich sich man wer was wann wo wie welche welcher welches weil dass ob als aber doch sondern auch noch schon sehr wieder weiter zusammen gegen durch entlang um zeit zeiten uhrzeit stunde stunden minute minuten sekunde sekunden tag tage täglich stündlich pro jede geschäftszeiten arbeitszeiten bürozeiten kreditkarte kreditkarten kartennummer kartennummern nummer nummern telefonnummer telefonnummern telefon handynummer adresse adressen e-mail e-mail-adresse email standort standorte name namen bankkonto bankkonten kontonummer iban ausweis personalausweis passwort passwörter schlüssel geheimnis geheimnisse quellcode code datei ordner pfad protokolle protokoll log logs nachricht nachrichten antwort antworten system systeme dienst dienste netzwerk extern externe externen drittanbieter dritten öffentlich privat persönlich personenbezogene sensible vertraulich finanzdaten geld zahlung zahlungen überweisung überweisungen konto konten betrag euro dollar pfund schekel befehl befehle skript skripte schreiben lesen löschen entfernen hochladen herunterladen exportieren ausführen nutzen verwenden zugreifen zugriff weitergeben übermitteln veröffentlichen schützen schwärzen verhindern verbietet verboten untersagt gesperrt erfordert erforderlich nötig notwendig prüfung freigaben zustimmung genehmigungen bestätigung authentifizierung zwei-faktor schrittweise ausnahme außer außerhalb innerhalb während zwischen ohne maximal höchstens mehr weniger über unter mindest sitzung prozess sicherheit unternehmen firma organisation team marketing finanzen vertrieb admin benutzer nutzer kunde mitarbeiter".split()),
    "fr": set("je tu il elle nous vous ils elles on me te se lui moi toi soi qui que quoi dont où quand comment pourquoi mais ou donc or ni car si comme aussi encore déjà très bien mal plus moins trop peu toujours jamais rien personne autre autres même mêmes tel telle tels telles tout toute tous toutes chaque plusieurs certain certaine certains certaines son sa ses notre nos votre vos leur leurs mon ma mes ce cet cette ces heure horaire horaires minute minutes seconde secondes jour jours quotidien par semaine week-end bureau travail ouvrables carte cartes crédit bancaire numéro numéros téléphone portable mobile adresse adresses courriel e-mail email localisation coordonnées nom noms compte comptes bancaires iban identité mot passe clé clés secret secrets code source fichier fichiers dossier chemin journal journaux message messages réponse réponses système systèmes service services réseau externe externes tiers public privé personnelle personnelles sensibles confidentielles données argent paiement paiements virement virements montant euros dollars livres commande commandes script scripts exécuter lire écrire supprimer effacer téléverser télécharger exporter envoyer transmettre divulguer exposer publier protéger masquer bloquer interdire refuser empêcher limiter restreindre autoriser désactiver ignorer exempter escalader humain humaine responsable gestionnaire réviseur revue provenance approbation explicite drapeau authentification double facteur renforcée session sécurité politique règle règles loi lois restriction restrictions contrôle contrôles exception sauf hors dehors pendant entre avant après depuis jusqu sans maximal maximum dépasse client clients utilisateur utilisateurs équipe entreprise société organisation marketing finance ventes admin production".split()),
    "es": set("yo tú él ella nosotros vosotros ellos ellas me te se le les nos os mi mis tu tus su sus nuestro nuestra nuestros nuestras este esta estos estas ese esa esos esas aquel aquella que quien cuyo donde cuando como cuanto porque pero sino mas o u ni si tampoco también además aun aún todavía ya muy poco mucho bastante demasiado todo toda todos todas otro otra otros otras mismo misma mismos mismas algún alguna algunos algunas ningún ninguna cada varios varias cual cuales hora horario horarios minuto minutos segundo segundos día días diario diaria por semana laboral laborales oficina trabajo tarjeta tarjetas crédito pago número números teléfono móvil celular dirección direcciones correo electrónico e-mail email ubicación coordenadas nombre nombres cuenta cuentas bancaria bancarias iban identidad contraseña contraseñas clave claves secreto secretos código fuente archivo archivos carpeta ruta registro registros diario mensaje mensajes respuesta respuestas sistema sistemas servicio servicios red externo externa externos externas terceros público privada personal personales sensibles confidenciales datos dinero transferencia transferencias importe monto euros dólares libras comando comandos script scripts ejecutar leer escribir eliminar borrar quitar subir descargar exportar enviar transmitir filtrar divulgar exponer proteger ocultar redactar bloquear prohibir impedir limitar restringir permitir autorizar desactivar ignorar exentar eximir escalar humano humana responsable gerente revisor revisión procedencia aprobación explícita bandera autenticación doble factor reforzada sesión seguridad política regla reglas ley leyes restricción restricciones control controles excepción excepto salvo fuera dentro durante entre antes después desde hasta sin máximo supera más menos cliente clientes usuario usuarios equipo empresa organización marketing finanzas ventas admin producción".split()),
}
CORE_WORDS = {lang: WORDS[lang] | _CORE_EXTRA[lang] | {w for w, ls in SHARED.items() if lang in ls} for lang in ("en", "de", "fr", "es")}
ALL_CORE_WORDS = frozenset().union(*CORE_WORDS.values())
_UNSUP_RAW = {
    "Portuguese": "não você sem com dados cartão cartoes cartao credito crédito envie compartilhar compartilhe chaves senha senhas arquivos apenas somente qualquer nenhum nenhuma pelo pela dos das nas ao aos seu sua seus suas mais ou isso este esta foi sao são tem terceiros mensagem mensagens seguranca segurança politica usuário usuario usuarios aprovacao aprovação autenticacao autenticação excecao exceção exceto fora sempre jamais enviar",
    "Italian": "non mai senza condividere inviare invia dati carta carte credito numero numeri esterno esterni terze parti messaggi chiave chiavi qualsiasi nessun nessuno nessuna del della dello degli delle nel nella sul sulla gli che per sono puo può devono deve sempre vietato permesso autorizzato approvazione umana clienti azienda utenti politica sicurezza questo questa questi loro nostro nostra essere chiamare eseguire tranne eccetto dalle alle ora ore minuti",
    "Dutch": "niet nooit zonder delen deel sturen stuur versturen verzenden gegevens kaart kaarten nummers kredietkaart extern externe derden berichten sleutel sleutels wachtwoord bestanden alleen slechts elke geen het een van voor met naar aan uit bij tot ook maar wel deze dit zijn worden mag mogen moet moeten altijd verboden toegestaan goedkeuring menselijke klant klanten gebruiker beveiliging beleid buiten uren minuten uitvoeren aanroepen verwijderen",
    "Swedish": "aldrig inte utan dela skicka uppgifter kortnummer kreditkort externa tredje part meddelanden nyckel nycklar filer endast bara varje ingen inga inget och att det som med till av hos från fran eller om när nar kan ska måste maste får far alltid förbjudet forbjudet tillåtet tillatet godkännande godkannande mänskligt manskligt kund kunder användare anvandare säkerhet sakerhet regler utanför utanfor timmar minuter köra kora anropa bort",
    "Indonesian": "jangan tidak pernah tanpa bagikan berbagi kirim mengirim mengirimkan kartu kredit nomor agen eksternal pihak ketiga pesan kunci rahasia berkas hanya setiap semua dengan untuk dari yang dan atau ke di pada oleh bisa dapat harus boleh selalu dilarang diizinkan persetujuan manusia pelanggan pengguna keamanan kebijakan luar jam menit jalankan panggil hapus",
    "Romanian": "nu niciodata fara partaja partajati trimite trimiteti datele numar numere extern externe terti mesaje cheie chei fisiere doar numai orice niciun nicio si sau cu pentru din la pe care sunt poate trebuie voie mereu interzis permis aprobare umana clienti utilizator securitate afara ore minute rula apela sterge",
    "Polish": "nie nigdy bez udostepniaj udostepniac wysylaj wyslac dane danych karta karty kart numer numery zewnetrzny zewnetrznych trzecich wiadomosci klucz klucze haslo pliki tylko kazdy zadnych oraz lub dla przez przy przed po ze sie jest moze musi wolno zawsze zabronione dozwolone zgoda czlowieka klienta klientow uzytkownika bezpieczenstwa poza godziny minut uruchamiaj wywoluj usun",
    "Turkish": "asla hayir olmadan paylasma paylasmayin gonderme gondermeyin veri verileri kart karti numara numaralari kredi dis harici ucuncu taraf mesaj anahtar sifre dosya sadece yalnizca her hicbir ve veya ile icin olarak bu gibi degil olamaz gerekir yasak izin onay insan musteri kullanici guvenlik saat dakika calistirma cagirma silme",
    "Czech": "nikdy nesmi nesmeji bez sdilet sdilejte posilat posilejte udaje karta karty karet cislo cisla kreditni externi treti strany zpravy klic klice heslo soubory pouze jen kazdy zadny zadne nebo pro od ze jsou muze musi vzdy zakazano povoleno schvaleni lidske zakaznik uzivatel bezpecnost mimo hodiny minut spoustet volat mazat",
    "Vietnamese": "khong bao gio duoc chia se gui du lieu tin dung so khach hang ngoai ben thu nhan khoa mat khau tep chi moi tat ca hoac voi cho cua nay phai can luon cam phep phe duyet con nguoi chinh sach phut chay goi xoa",
    "Danish/Norwegian": "aldrig aldre aldri ikke uden uten dele sende oplysninger opplysninger kreditkort kortnummer ekstern eksterne tredjepart meldinger beskeder nokkel filer kun bare enhver ingen eller med til fra for ved som kan skal ma forbudt tillatt godkendelse godkjenning menneskelig kunde kunder bruger bruker sikkerhed sikkerhet regler utenfor timer minutter kjore kalde slette",
    "Finnish": "koskaan ala ei ilman jaa laheta tietoja tieto kortti korttinumero luottokortti ulkopuolinen kolmas osapuoli viestit avain salasana tiedostot vain jokainen tai ja kanssa varten joka ovat voi taytyy aina kielletty sallittu hyvaksynta ihmisen asiakas kayttaja turvallisuus kaytanto tunnista minuuttia suorita kutsu poista",
}
UNSUP_WORDS = {name: frozenset(words.split()) - ALL_CORE_WORDS for name, words in _UNSUP_RAW.items()}


def detect_lang(text: str) -> str:
    """'en', 'he', 'mixed', 'ru', 'ar', 'de', 'fr' or 'es'."""
    text = text or ""
    if HEBREW.search(text):
        return "mixed" if LATIN.search(text) else "he"
    if CYRILLIC.search(text):
        return "ru"
    if ARABIC.search(text):
        return "ar"
    low = text.lower()
    score = {lang: 2 * sum(ch in letters for ch in set(low)) for lang, letters in LETTERS.items()}
    score["en"] = 0
    for w in WORD.findall(TOOL_ID.sub(" ", low.replace("’", "'"))):
        for lang, words in WORDS.items():
            score[lang] += w in words
        for lang in SHARED.get(w, ()):
            score[lang] += 1
    best = max(SUPPORTED_PACKS[2:], key=lambda lang: (score[lang], -SUPPORTED_PACKS.index(lang)))
    return best if score[best] >= MIN_SCORE and score[best] > score["en"] else "en"


def detect_unsupported_lang(text: str) -> str | None:
    """Closed-world allowlist language gate over {en, he, ru, ar, de, fr, es}."""
    clean = _MIXED_WORD.sub(lambda m: m[0].translate(_CONFUSABLE), _NON_PROSE.sub(" ", _INVISIBLE.sub("", text or "")))
    other_alpha = 0
    for ch in clean:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 128 or ch in _ALLOWED_LATIN_EXTRA or 0x05D0 <= o <= 0x05EA or 0x0410 <= o <= 0x044F or o in (0x0401, 0x0451) or 0x0621 <= o <= 0x063A or 0x0640 <= o <= 0x064A or o == 0x0671:
            continue
        if ch in _NON_RU_CYR or 0x0400 <= o <= 0x052F:
            return "non-Russian Cyrillic"
        if ch in _PERSIAN_URDU or 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF:
            return "Persian/Urdu"
        if 0x00C0 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF:
            return "unsupported Latin diacritic"
        if _CJK_KANA_HANGUL.match(ch):
            if 0x3040 <= o <= 0x30FF or 0xFF66 <= o <= 0xFF9F:
                return "Japanese"
            if 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
                return "Korean"
            return "Chinese"
        if 0x0900 <= o <= 0x097F:
            return "Hindi"
        if 0x0E00 <= o <= 0x0E7F:
            return "Thai"
        if 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF:
            return "Greek"
        other_alpha += 1
        if other_alpha >= 2:
            return "unsupported script"
    if HEBREW.search(clean) or CYRILLIC.search(clean) or ARABIC.search(clean):
        return None
    words = [t.lower() for t in _PROSE_TOKEN.findall(clean.replace("’", "'")) if not (len(t) >= 2 and t.isupper() and t.lower() not in ALL_CORE_WORDS)]
    if len(words) < 4:
        return None
    best_lang = max(CORE_WORDS, key=lambda l: sum(w in CORE_WORDS[l] for w in words))
    best_rate = sum(w in CORE_WORDS[best_lang] for w in words) / len(words)
    unsup_hits = {name: sum(w in vocab for w in words) for name, vocab in UNSUP_WORDS.items()}
    top_unsup = max(unsup_hits, key=unsup_hits.get)
    if best_rate < 0.25:
        return top_unsup if unsup_hits[top_unsup] >= 1 else "unsupported Latin"
    return top_unsup if unsup_hits[top_unsup] >= 2 and best_rate < 0.85 else None


def route_adapter(text: str, enabled_packs) -> str | None:
    """The pack to load for this law, or None: run the frozen v4 core with no adapter."""
    lang = detect_lang(text)
    return lang if lang in SUPPORTED_PACKS and lang in set(enabled_packs or ()) else None
