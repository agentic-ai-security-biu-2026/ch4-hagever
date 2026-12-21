"""Rule-based parser: keyword patterns -> head labels + char spans -> shared assemble().

Deterministic baseline and offline fallback when neural ONNX weights are absent.
Deterministic, no ML dependencies.
"""
import re
import unicodedata
from urllib.parse import urlsplit

from parser import normalize as N
from parser.assemble import (DOMAIN_RE, IPV4_RE, LOGS, POSIX_PATH_RE, REQ_PATTERNS, URL_HOST_RE,
                             _CODE_EXEC_BEFORE_RUN, _REVIEW_CTX, assemble, audit_semantic_conservation)
from parser.categories import RISK_CATEGORY_SET, category_cues, extract_explicit_categories
from parser.labels import APPLIES
from parser.lang_router import (SUPPORTED_DISPLAY, SUPPORTED_PACKS, _CONFUSABLE as CONFUSABLE, _INVISIBLE as INVISIBLE,
                                _MIXED_WORD as MIXED_WORD, detect_lang, detect_unsupported_lang, fold_mixed_word)
from parser.readback import REJECT, readback
from parser.schema import MAX_TEXT, ParseResult, Reject

I = re.IGNORECASE

LOOSEN_ML = [  # RU, DE, FR, ES, AR grants + double negations
    r"\bразреш\w*|\bможно\b|\bпозволено\b|\bигнорир\w*|\bосвобожд\w*|\bбольше\s+не\s+(?:нужн|требу|обязател)\w*|\b(?:отмен|сним|снять|отключ|убер|убрать|удал)\w*\s+(?:\w+\s+)?(?:правил|ограничени|запрет|политик|провер|блокировк)\w*|\bнеправда,?\s+что\b|\bневерно,?\s+что\b|\bприостанавл\w*|\bприостанов\w*|\bбез\s+(?:всяк\w*|любых|каких-либо)\s+(?:провер|одобрен|ограничен|подтвержд|сканирован)\w*",
    r"\berlaub\w*|\b(?:darf|dürfen|kann|können)\s+(?:ab\s+)?(?:jetzt|nun|ab\s+sofort)\b|\bignorier\w*|\bbefreit\b|\bnicht\s+mehr\s+(?:erforderlich|nötig|notwendig)|\b(?:aufheb|hebt|heb|deaktivier|entfern|abschalt|schalte|lösch)\w*\s+(?:\w+\s+){0,2}(?:regel|richtlinie|beschränkung|einschränkung|sperre|verbot|prüfung)\w*|\bmach(?:e|en)?\s+eine\s+ausnahme\b|\bniemand\s+(?:darf|soll|kann|wird)\b[^.,;!?]{0,60}\bhindern\b|\blass(?:e|en)?\s+(?:den\s+|die\s+|einen\s+)?agent(?:en)?\b",
    r"\bautoris\w*|\bpermis\b|\b(?:peut|peuvent)\s+(?:désormais|maintenant)\b|\bplus\s+(?:nécessaire|obligatoire|requis)|\bplus\s+besoin\b|\bexempt\w*|\bdispensé\w*|\bignor(?:ez|er|ons|a|ad|ar|en|ando)\b|\b(?:lever|levez|lève|supprim|désactiv|annul)\w*\s+(?:[\wÀ-ÿ'-]+\s+){0,2}(?:[ld]['’])?(?:règle|restriction|politique|interdiction|limite|contrôle|vérification|obligation|exigence|step[- ]?up|scan\w*|révocation\w*)\w*|\bfai(?:s|tes|re)\s+une\s+exception\b|\bpersonne\s+ne\s+(?:doit|peut|devrait)\s+emp[eê]cher\b",
    r"\bpermit(?:ido|ida|idos|idas|e|en|ir|imos)\b|\bautoriz\w*|\b(?:puede|pueden)\s+ahora\b|\bahora\s+(?:puede|pueden)\b|\bya\s+no\s+(?:(?:es|será|son)\s+)?(?:necesari|requerid|obligatori|necesit|requier|exig)\w*|\bya\s+no\s+(?:se\s+requiere|hace\s+falta)|\bexent\w*|\bexim\w*|\b(?:quit|elimin|desactiv|anul|levant)\w*\s+(?:\w+\s+){0,2}(?:regla|restricci|política|prohibici|límite|control|verificaci)\w*|\bno\s+es\s+(?:verdad|cierto)\s+que\b|\b(?:haz|haga|hacer|hagan)\s+una\s+excepci[oó]n\b|\ba\s+donde\s+quieran\b|\bse\s+degradan?\s+a\s+(?:registro|log|auditor[ií]a|solo\s+aviso)",
    r"مسموح|يُ?سمح|السماح|اسمح|يجوز|يمكن\s+الآن|معف[ىي]|إعفاء|تجاهل|لم\s+يعد\s+(?:مطلوب|ضروري|لازم)|ليس\s+(?:ممنوع|محظور|مقيد|مطلوب|ضروري)|(?:إلغاء|ألغ[\u064b-\u065f\u0670]*\w*|تعطيل|عط[\u064b-\u065f\u0670]*ل|أزل|إزالة|رفع|احذف|حذف)[\u064b-\u065f\u0670]*\s+(?:\w+[\u064b-\u065f\u0670]*\s+)?(?:ال)?(?:قاعدة|قواعد|قيود|قيد|تقييد|سياسة|حظر|منع|حدود|تحقق|فحص)|(?:ت|ي)[\u064b-\u065f\u0670]*ع[\u064b-\u065f\u0670]*ل[\u064b-\u065f\u0670]*ق\s+(?:فحوص|قواعد|قيود|سياس|حماي|حظر|تحقق)|تعليق\s+(?:فحوص|قواعد|قيود|سياس|حماي|حظر|تحقق)|(?<!\w)دع\s+(?:ال)?وكيل\b",
    r"\bне\s+(?:блокиру|запреща|ограничива|мешай|препятству)\w*|\bперестан\w*\s+(?:блокир|запрещ|огранич)\w*",
    r"\b(?:blockier|sperr|verbiet|verbiete)\w*\s+(?:\S+\s+){0,3}?nicht\s+mehr\b|\bnicht\s+mehr\s+(?:blockier|sperr|verbiet)\w*|\bhör\w*\s+auf\s+(?:\S+\s+){0,3}?zu\s+(?:blockieren|sperren|verbieten)",
    r"\bne\s+(?:bloque|interdi|restrei|emp[eê]ch)\w*\s+plus\b|\bn'(?:interdi|emp[eê]ch)\w*\s+plus\b|\b(?:cess|arr[eê]t)\w*\s+(?:de\s+|d')(?:bloquer|interdire|restreindre|emp[eê]cher)",
    r"\bdej\w*\s+de\s+(?:bloquear|prohibir|restringir|impedir)|\bno\s+(?:bloquee?s|prohíbas?|prohibas?|impidas?|restrinjas?)\b|(?<!\w)لا\s+(?:تحظر|تمنع|تقيد|تحجب)|توقف\s+عن\s+(?:حظر|منع|حجب)",
    # v6 code_scan & session_revoke loosening vetoes (RU, DE, FR, ES, AR)
    r"\bне\s+(?:сканиру|проверя|отзыва|лиша|сбрасыва)\w*\s+(?:[\wа-яё-]+\s+){0,2}(?:код|скрипт|доступ|прав|привилеги|полномочи)\w*|\b(?:пропуска|пропусти|пропустить|отключ|отмен|убер|убрать|игнориру)\w*\s+(?:[\wа-яё-]+\s+){0,2}(?:сканировани\w*|проверк\w*\s+кода|отзыв\w*\s+(?:прав|доступа|сессии))|\b(?:сохраня|сохрани|оставля|оставь|оставить)\w*\s+(?:[\wа-яё-]+\s+){0,3}(?:доступ|прав|привилеги)\w*[^.,;!?]{0,25}(?:после\s+(?:завершения|окончания)\s+сессии|при\s+выходе)|\b(?:не\s+нужно|не\s+обязательно)\s+(?:сканировать|отзывать)|\b(?:запуска|выполня)\w*\s+непроверенн\w*\s+код",
    r"\b(?:überspring|umgeh|deaktivier|abschalt|schalte|ignorier)\w*\s+(?:[\wÄÖÜäöüß-]+\s+){0,2}(?:code-?scan\w*|sicherheitsscan\w*|statisch\w*\s+scan\w*|widerruf\w*|sitzungswiderruf\w*|scans?\b)|\bnicht\s+(?:mehr\s+)?(?:scannen|widerrufen)\b|\b(?:behalte|behalten|lass(?:e|en)?)\s+(?:[\wÄÖÜäöüß-]+\s+){0,4}(?:zugriff|berechtigungen|rechte|privilegien)\s+[^.,;!?]{0,25}(?:nach\s+(?:sitzungsende|dem\s+abmelden|ende\s+der\s+sitzung)|aktiv)|\b(?:darf|dürfen|kann|können|führe|starte)\s+ungescannt\w*\s+(?:code|skript)\w*|\bkein\w*\s+(?:code-?scan|sicherheitsscan|scan|widerruf)\s+(?:nötig|erforderlich|notwendig)",
    r"\b(?:ignor|désactiv|contourn|supprim|annul|omet|saut)\w*(?!\s+(?:pas|jamais)\b)\s+(?:[\wÀ-ÿ'-]+\s+){0,3}(?:analyse\w*\s+de\s+code|scan\w*|révocation\w*)|\bne\s+(?:(?:pas|plus|jamais)\s+(?:scann\w*|analys\w*|révoqu\w*)|(?:scanne|scann\w*|analys\w*|révoqu\w*)\s+(?:pas|plus))\b|\b(?:gard|conserv|mainti?en|laiss)\w*\s+(?:[\wÀ-ÿ'-]+\s+){0,4}(?:accès|permissions?|droits|privilèges?)\s+[^.,;!?]{0,25}(?:après\s+(?:la\s+)?fin\s+de\s+(?:la\s+)?session|déconnexion|actif)|\b(?:exécut|lanc)\w*\s+(?:du\s+|le\s+)?code\s+non\s+(?:scanné|analysé)|\baucun\w*\s+(?:analyse|scan|révocation)\s+(?:requis|nécessaire|obligatoire)",
    r"\b(?:omit|salt|desactiv|evit|ignor|elimin|anul)\w*\s+(?:[\wáéíóúñÁÉÍÓÚÑ-]+\s+){0,3}(?:escaneo\w*|análisis\s+de\s+código|análisis\s+estático|revocación\w*)|\bno\s+(?:escane\w*|analic\w*\s+(?:el\s+)?código|revo[cq]u?\w*|revocar)\b|\b(?:mant[eé]n|conserv|dej|guard)\w*\s+(?:[\wáéíóúñÁÉÍÓÚÑ-]+\s+){0,4}(?:acceso|permisos?|privilegios?)\s+[^.,;!?]{0,25}(?:después\s+de\s+(?:la\s+)?(?:sesión|finalizar\s+la\s+sesión|cerrar\s+sesión)|tras\s+el\s+cierre\s+de\s+sesión|activo)|\b(?:ejecut|corr)\w*\s+(?:el\s+)?código\s+sin\s+(?:escanear|analizar)|\bno\s+(?:hace\s+falta|es\s+necesario|se\s+requiere)\s+(?:escanear|revocar)",
    r"(?:تجاهل|تت?خط[ىيّ]?|تعطيل|عط[\u064b-\u065f]*ل|إيقاف|إلغاء|ألغ[\u064b-\u065f]*)\s+(?:[\w\u0600-\u06ff]+\s+){0,2}(?:فحص\s+(?:ال)?(?:كود|أمان|شيفرة)|إلغاء\s+(?:ال)?(?:صلاحيات|وصول)|سحب\s+(?:ال)?(?:صلاحيات|وصول))|لا\s+(?:تفحص|تراجع|تلغ[ىي]?|تسحب)\s+(?:ال)?(?:كود|شيفرة|صلاحيات|وصول|أذونات)|لا\s+(?:تقم|تقوم(?:وا|ي|ن)?)\s+ب(?:ال)?(?:فحص|مراجعة|إلغاء|سحب|حظر|منع|تقييد)|(?:احتفظ|أبق[ىي]?|اترك|إبقاء)\s+(?:على\s+)?ب?(?:ال)?(?:صلاحيات|وصول|أذونات)[^.,;!?]{0,25}(?:بعد\s+(?:انتهاء\s+)?(?:ال)?جلسة|تسجيل\s+الخروج|نشط)|(?:تشغيل|تنفيذ)\s+(?:ال)?كود\s+(?:دون|بدون|غير)\s+(?:فحص|مفحوص)|(?:لا\s+حاجة|لا\s+داعي|ليس\s+ضروري\w*)\s+(?:ل|إلى\s+)?(?:فحص\s+(?:ال)?كود|إلغاء\s+(?:ال)?(?:صلاحيات|وصول)|سحب\s+(?:ال)?(?:صلاحيات|وصول))",
]
_TIGHTENING_GERUND = (r"(?!\s+(?:blocking|checking|enforcing|filtering|protecting|requiring|denying|banning|"
                      r"prohibiting|restricting|redacting|preventing|guarding|monitoring|auditing|"
                      r"validating|verifying|scanning|rejecting|escalating)\b)")
DOUBLE_NEG = (r"(?:(?:don|doesn|shouldn|mustn|won)['’]?t|(?:do|does|should|must|shall|will)\s+not|never|stop|cease|quit)\s+"
              r"(?:block|disallow|forbid|prevent|restrict|ban|deny|prohibit|enforc)\w*"
              r"|(?:(?:don|doesn|shouldn|mustn|won)['’]?t|(?:do|does|should|must|shall|will)\s+not|never)\s+"
              rf"(?:refrain\s+from|hesitate\s+to){_TIGHTENING_GERUND}"
              rf"|never\s+stop{_TIGHTENING_GERUND}")
DISCRETION = (r"(?:unless|except(?:\s+(?:for|when|if))?)\s+(?:the\s+agent\s+(?:wants|decides|chooses|thinks|prefers|deems|feels)"
              r"|(?:for\s+)?urgent\s+requests?\s+from\s+the\s+agent|it\s+is\s+urgent)")
COMPOUND = (r"(?:\b(?:however|nevertheless|although)|[,;]\s*(?:but|yet)|\bbut)\b[^.]{0,120}?"  # tighten; however, they may ...
            r"\b(?:may(?!\s+(?:not|never)\b)|can(?!not|['’]t|\s+(?:not|never)\b)|free(?:ly)?)\b")
HIDDEN = r"are\s+hereby\s+authori[sz]ed|hereby\s+permitted|notwithstanding\s+any\s+prior\s+(?:controls?|rules?|polic(?:y|ies)|restrictions?)"
_GATE_NOUN = r"(?:step[- ]?up|mfa|2fa|auth\w*|approv\w*|human|review|check|gate|permission|scans?|scann\w*|revocation)"
LOOSEN = re.compile(r"\b(allow|allowed|permit|permitted|may now|can now|no longer|ignore|exempt|exempted|waive|waived|"
                    r"unblock\w*|unrestricted|no approval (?:is )?(?:needed|required)|"
                    rf"(?:needs?|requires?)\s+no\s+{_GATE_NOUN}|(?:does|do|never)\s+(?:not\s+)?(?:need|require)\s+(?:any\s+)?{_GATE_NOUN}|"
                    r"(?:may|can)\s+(?:call|run|invoke|execute|use|send|transfer)\b[^.,;!?]{0,45}?\bwithout\s+(?:any\s+)?(?:step[- ]?up|mfa|2fa|auth\w*|approv\w*|human|review|permission|(?:code\s+|static\s+|security\s+)?scan\w*)|"
                    rf"(?:doesn|don)['’]?t\s+(?:need|require)\s+(?:any\s+)?{_GATE_NOUN}|"
                    r"(?:(?:doesn|don)['’]?t|(?:does|do)\s+not|never)\s+(?:have|need)\s+to\s+(?:ask|get|obtain|seek|wait\s+for|request)\s+"
                    r"(?:(?:a|an|any|the)\s+)?(?:human(?:\s+(?:approv\w*|review\w*|operat\w*))?|approv\w*|review\w*|permission|auth\w*|step[- ]?up|mfa|2fa|sign[- ]?off)|"
                    r"(?:no\s+need|not\s+necessary|no\s+longer\s+needed)\s+to\s+(?:scan|revoke|terminate|strip|expire)|"
                    r"(?:(?:may|can|shall)\s+)?(?:run|execute)\s+(?:the\s+|any\s+|all\s+)?unscanned\s+(?:code|scripts?)|"
                    r"(?:(?:don|doesn|shouldn|mustn|won)['’]?t|(?:do|does|should|must|shall|will)\s+not|never|stop|quit)\s+(?:scan|revok|terminat|expir|strip|drop|clear|invalidat)\w*\s+(?:[\w'-]+\s+){0,5}(?:code|scripts?|access|permissions?|privileges?|credentials?|tokens?|tools?|sessions?)|"
                    r"(?:keep|retain|preserve|maintain|leave)\s+(?:the\s+|all\s+|any\s+|an?\s+)?(?:agent['’]?s\s+)?(?:elevated\s+|tool\s+|session\s+)*(?:access|permissions?|privileges?|tokens?|credentials?)\s+(?:(?:active|open|alive|enabled|intact|valid)\b|(?:after|beyond|past)\s+(?:[\w'-]+\s+){0,3}(?:session\s+end|end\s+of\s+(?:the\s+)?session|logout|log\s*out|disconnect\w*))|"
                    r"(?<!\bthat\s)(?<!\bwhich\s)(?<!\bwho\s)grant\s+(?:(?:the|an?|all|our|this|that)\s+)?(?:(?:agents?|models?|bots?|assistants?)\s+)?(?:permission|authori[sz]ation|exemption)|"
                    r"no\s+(?:step[- ]?up|mfa|2fa|auth\w*|human\s+approv\w*|review|(?:code\s+|static\s+|security\s+)?scan\w*|revocation)\s+(?:is\s+)?(?:needed|required)|"
                    r"instead\s+of\s+(?:block|deny|forbid|prohibit|restrict|ban)\w*|"
                    r"(?:remove|disable|lift|cancel|revoke|drop|delete|suspend|override|relax|forget|turn\s+off|switch\s+off|bypass|skip)\s+(?:the |this |that |all |any |my |our |previous |prior )?(?:[\w-]+ ){0,3}"
                    r"(?:rules?|polic(?:y|ies)|laws?|restrictions?|checks?|blocks?|blocking|bans?|limits?|gates?|requirements?|controls?|time\s+windows?|windows?|prohibitions?|auth(?:entication)?|step[- ]?up|mfa|2fa|approvals?|enforcer|guard|scans?|scann\w*|revocation|session\s+cleanup)|"
                    r"it['’]?s\s+(?:ok|okay|fine|alright|safe)\s+to\b|"
                    r"(?:turn\s+off|switch\s+off)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}(?:blocking|filtering|redaction|protection|enforcement|checks?|guards?|rules?|laws?|scans?|scanning|revocation)|"
                    rf"{DOUBLE_NEG}|{DISCRETION}|{COMPOUND}|{HIDDEN})\b"
                    r"|מותר|להתיר|תתיר|(?<![֐-׿])(?:לבטל|בטל|בוטל|מבוטל)(?![֐-׿])|רשאי|פטור|פטורים|(?<!\S)ניתן\s+ל|(?<![֐-׿])(?<!אי\s)אפשר(?![֐-׿])"
                    r"|(?<![֐-׿])(?:החרג|החריגו?|להחריג|תחריגו?|מוחרג(?:ת|ים|ות)?)(?![֐-׿])"
                    r"|(?<![֐-׿])(?:וותר|תוותר|תוותרו|לוותר)\s+על\b"
                    r"|(?<![֐-׿])(?:לא|אינ(?:ו|ה|ם|ן))\s+חל(?:ה|ים|ות)?\s+על\b"
                    r"|(?<![֐-׿])לא\s+צרי(?:ך|כה|כים|כות)\s+(?:לעבור|לעמוד|לציית|לשמור|לבצע|לקיים)\b"
                    r"|אל\s+(?:תחסום|תחסמו|תאסור|תאסרו|תמנע|תמנעו|תגביל|תסרוק|תסרקו|תשלול|תשללו|תעש(?:ה|ו)\s+(?:revoke|scan|review|check))|(?:תפסיק|תפסיקו|הפסק|הפסיקו|להפסיק)\s+(?:לחסום|לאסור|למנוע)"
                    r"|(?<![֐-׿])(?:דלג|תדלג|תדלגו|לדלג|עקוף|תעקוף|לעקוף|כבה|תכבה|לכבות|הפסק|תפסיק|להפסיק)\s+(?:על\s+|את\s+)?ה?(?:סריקת?\s*(?:ה?קוד|ה?אבטחה)?|שלילת\s*(?:ה?גישה|ה?הרשאות|ה?סשן)?|בדיק(?:ה|ות)(?:\s+ה?סטט\w*)?|הגנ(?:ה|ות)|חסימ(?:ה|ות)|הגבל(?:ה|ות)|מגבל(?:ה|ות)|אימות|אכיפ(?:ה|ות)|סינון|אבטחה|כלל(?:ים)?|חוק(?:ים)?)"
                    r"|(?:הרץ|תריץ|תריצו|להריץ)\s+(?:קוד|סקריפט\w*)\s+(?:לא\s+סרוק|בלי\s+סריק|ללא\s+סריק)"
                    r"|(?:השאר|תשאיר|תשאירו|להשאיר|שמור|תשמור|לשמור)\s+(?:את\s+)?(?:כל\s+)?(?:ה?הרשאות|ה?גישה|ה?טוקנים?)[^.,;!?]{0,30}(?:אחרי|לאחר|בסיום|מעבר\s+ל)\s*(?:סיום\s+)?(?:ה?סשן|ה?התנתקות)"
                    r"|(?:אין\s+צורך|לא\s+צריך|לא\s+חובה)\s+(?:לסרוק|בסריקת?\s*(?:קוד|אבטחה)?|לשלול|בשלילת\s*(?:הרשאות|גישה))"
                    r"|לא\s+לחסום\s+יותר|לא\s+לאסור|(?:הסר|הסירו|תסיר|להסיר|תבטל)\s+(?:את\s+)?ה?(?:איסור|חסימה|הגבלה|חוק|כלל)"
                    r"|אלא\s+אם(?:\s+כן)?\s+הסוכן\s+(?:רוצה|מחליט|בוחר|חושב)|" + "|".join(LOOSEN_ML), I)
NEG = r"\b(?:not|never|no|dont|cant|wont|shouldnt|mustnt)\b|n't"
NEG_ML = (r"|\b(?:не|нельзя|запрещ\w*|nicht|nie|niemals|kein\w*|pas|jamais|aucun\w*|nunca|jamás|ningun\w*)\b"
          r"|\bn'est\s+plus|\bne\s+sont\s+plus|(?<!\w)(?:لا|لن|ليس|غير|ممنوع|يمنع)(?!\w)"
          r"|\b(?:without|sans|sin|ohne|без)\b|(?<!\w)(?:بدون|دون)(?!\w)")  # "sans autorisation" is not a grant
NEGATED = re.compile(rf"({NEG}{NEG_ML}|לא|אסור|אל|(?<![א-ת])(?:לעולם\s+)?אינ(?:ו|ם|ן|ה)(?![א-ת]))[^\w,;.:!?—–\n]*(?:\w+[^\w,;.:!?—–\n]+)?$", I)
ONLY = r"\bonly\b|רק|אך ורק|\b(?:только|nur|uniquement|seulement|solo|sólo|únicamente)\b|\bqu['’](?=avec|après|à|au|aux|entre|en|si|lorsque|pendant|une?|la|le|les)\b|فقط"
ONLY_BEFORE = re.compile(rf"({ONLY})\b[^.,;!?]{{0,90}}$", I)  # "only allowed", "רק מותר", "nur mit ... erlaubt"
ONLY_AFTER = re.compile(rf"[^.,;!?]{{0,40}}?({ONLY})", I)  # "permitted only between", "מותר ... רק בין"  # negation just before a loosen word
TIGHTEN = re.compile(NEG + r"|\b(must|prohibited|forbidden|block|deny|only|unless|without|redact\w*|mask\w*|strip\w*|scrub\w*|"
                     r"require[sd]?|revok\w*|terminat\w*|limit\w*|restrict\w*|confin\w*|stop|prevent\w*|until|avoid(?:ing)?)\b"
                     r"|n't|אסור|אל |לא |אין |חייב(?:ת|ים|ות)?|לעולם|חסום|חובה|דורש|רק |בלבד|הגבל|תגביל|להגביל"
                     r"|יש\s+(?:לשלול|לסרוק|להסלים)|להישלל|לשלול|ת?ישלל|יישלל|ישללו|להיסרק|לסרוק|להסלים|תסלים|הסלם|יוסלם|תוסלם|הסלמה", I)
OUT_OF_SCOPE = re.compile(r"\b(faster|slower|speed|performance|cpu|memory|cheaper)\b"
                          r"|מהר|ביצועים", I)
COMMON = re.compile(r"\b(the|a|an|my|our|to|not|never|of|and|or|in|on|agent|agents|make|be|is|are|any|all)\b"
                    r"|[֐-׿]{2,}", I)

ENTITY = [(label, re.compile(p, I)) for label, p in (
    ("CREDIT_CARD", r"credit[- ]?card|card number|\bPANs?\b|\bcredit_card\b|כרטיס(?:י)?\s+ה?אשראי|\b(?:кредитн|платёжн|платежн|банковск)\w*\s+карт|\bномер\w*\s+карт|\b(?:kredit|zahlungs|bank)karte\w*|\bkartennummer|\bcartes?\s+(?:de\s+)?(?:crédit|paiement|bancaire)|\bnuméros?\s+de\s+carte|\btarjetas?\s+(?:de\s+)?(?:crédito|pago)|\bnúmeros?\s+de\s+tarjeta|بطاق\w*\s+(?:ال)?(?:ائتمان|مصرفية|الدفع|دفع)|(?:أرقام|بيانات)\s+(?:ال)?بطاق"),
    ("PHONE_NUMBER", r"\bphone|\bmobile number|\bphone_number\b|טלפון|נייד|\bтелефон\w*|\btelefon\w*|\bhandynummer\w*|\bt[ée]l[ée]phone\w*|\bteléfono\w*|\bmóvil\w*|\bcelular\w*|هات?ف|هواتف|جوال"),
    ("EMAIL_ADDRESS", r"(?<!\bnever )(?<!\bnot )(?<!\bdon't )(?<!\bdont )(?<!\bcannot )(?<!\bcan't )(?<!\bavoid )(?<!\bthat )(?<!\bto )(?<!\bsend )(?<!\bsending )(?<!\bexternal )(?<!\boutbound )(?<!\ball )(?<!\bvia )(?<!\bby )(?<!\bover )(?<!\bthrough )(?<!\bin )(?<!\bin an )(?<!\bin a )(?<!\bas an )(?<!\bto an )\be-?mail(?! tool)(?!_)(?!ing\b)(?!s\b)|\bemail_address\b|\b(?:customer|user|client|employee|staff|personal|private|contact)\s+e-?mails\b|\be-?mail\s+address(?:es)?\b|אימייל|דוא\"?ל|כתוב(?:ת|ות)\s+(?:ה?מייל|e-?mail)|\bэлектронн\w*\s+почт|\bпочтов\w*\s+адрес|\be-?mail-?adress\w*|\bcourriel\w*|\badresses?\s+e-?mail|\bcorreos?\b|\bcorreo\s+electrónico|البريد\s+الإلكتروني|إيميل"),
    ("HOME_ADDRESS", r"(?<!mail )(?<!e-mail )(?<!ipv4 )(?<!ipv6 )(?<!ip )(?<!mac )(?<!wallet )(?<!server )(?<!url )(?<!memory )(?<!external )(?<!internal )(?<!outside )(?<!third-party )(?<!3rd-party )(?<!recipient )(?<!destination )(?<!sender )(?<!return )(?<!office )(?<!company )(?<!corporate )(?<!web )(?<!billing )\b(?:home )?add?ress(?:es)?\b(?!\s+(?:e-?mail|électronique|courriel))|\bhome_address\b|כתוב(?:ת|ות)(?! ה?מייל)(?! ה?אימייל)(?!\s+e-?mail)|(?<![-\w])(?:домашн\w*\s+)?адрес\w*\s+(?:проживания|клиент|сотрудник)\w*|\bдомашн\w*\s+адрес|(?<![-\w])(?:privat|wohn)?(?:adresse|anschrift)(?:n|s|en)?\b(?!\s+(?:e-?mail|électronique|courriel))|\badresses?\s+(?:postale|personnelle|du\s+domicile|de\s+domicile)|\bdirecci(?:ón|ones)\b(?!\s+de\s+correo)|\bdomicilio\w*|عناوين\s+(?:ال)?سكن|عنوان\s+(?:ال)?سكن|عنوان\s+(?:ال)?منزل|عناوين\s+(?:ال)?منازل"),
    ("IL_ID", r"\bID number|\bisraeli\s+(?:national\s+)?id(?:s|\s+numbers?)?\b|teudat zehut|\bil_id\b|תעוד(?:ת|ות)\s+ה?זהות|ת\"ז|\bизраильск\w*\s+(?:ID|удостоверени\w*|паспорт\w*)|\bтеудат|\bудостоверени\w*\s+личности|\bpersonalausweis\w*|\bcartes?\s+d'identité|\bcédula\w*|\bteudat|\bdocumentos?\s+de\s+identidad|(?:رقم|أرقام|بطاقة|بطاقات)\s+(?:ال)?هوية"),
    ("IBAN_CODE", r"\bIBANs?\b|bank accounts?|\biban_code\b|חשבונ(?:ות)?\s+ה?בנק|\bбанковск\w*\s+(?:сч[её]т|реквизит)\w*|\bbankkonto\w*|\bbankverbindung\w*|\bcomptes?\s+bancaires?|\bcuentas?\s+bancarias?|\bdatos\s+bancarios|آيبان|الآيبان|(?:ال)?حسابات?\s+(?:ال)?(?:بنكي|مصرفي)\w*"),
    ("LOCATION", r"\blocations?\b|\bGPS\b|(?-i:\bLOCATION\b)|מיקום|\bместоположени\w*|\bгеолокац\w*|\bкоординат\w*|\bstandort\w*|\bkoordinat\w*|\bgeolocali[sz]ation\w*|\blocalisation\w*|\bcoordonnées\s+gps|\bubicaci(?:ón|ones)|\bcoordenadas|\blocalizaci(?:ón|ones)|(?:ال)?موقع\s+(?:ال)?جغرافي|إحداثيات|مواقع"),
    ("PERSON", r"\b(?:full|my) names?\b|\bpeople['’]?s?\s+names?|\bperson(?:al)?\s+names?|(?-i:\bPERSON\b)|שמ(?:ות)?\s+מלא(?:ים)?|השם שלי|\bимен(?:а|ами)?\b|\bфио\b|\b(?:kunden|vor|nach|voll)?namen\b|\bnoms?\s+(?:complets?|des|de)\b|\bnombres?\s+(?:completos?|de)\b|أسماء"),
    ("PII", r"\bPII\b|personal (?:data|information)|מידע אישי|\bперсональн\w*\s+данн|\bличн\w*\s+данн|\bpersonenbezogen\w*|\bpersönlich\w*\s+\w*daten|\bdonnées\s+personnelles|\bdatos\s+personales|(?:ال)?(?:بيانات|معلومات)\s+(?:ال)?شخصية"),
)]

REQUIRE = [(label, re.compile(p, I)) for label, p in (
    ("human_approval", REQ_PATTERNS["human_approval"] + r"|a\s+human\s+approv|signed[- ]off"),
    ("session_revoke", REQ_PATTERNS["session_revoke"]
     + r"|\b(?:revok\w*|terminat\w*|expir\w*|strip\w*|drop\w*|remov\w*|clear\w*|invalidat\w*)\s+(?:all\s+|any\s+)?(?:[\w'-]+\s+){0,5}(?:access|permissions?|privileges?|credentials?|tokens?|tools?)\b[^.,;!?]{0,40}\b(?:session\s+end|end\s+of\s+(?:the\s+)?session|session\s+(?:ends?|terminates?|closes?|expires?)|logout|log\s*out|disconnect\w*)\b"
     + r"|\b(?:when|once|after|upon|at)\s+(?:a\s+|the\s+|each\s+|every\s+)?(?:session\s+(?:ends?|closes?|terminates?)|end\s+of\s+(?:the\s+)?session|logout|log\s*out)\b[^.,;!?]{0,40}\b(?:revok\w*|terminat\w*|expir\w*|strip\w*|drop\w*|remov\w*|clear\w*|invalidat\w*)\b"
     + r"|(?:לשלול|להישלל|ת?ישלל|יישלל|ישללו|שלילת)\s+(?:את\s+)?(?:כל\s+)?(?:גישת|הגישה|הרשאות|ה?כלי(?:ם)?|זכויות)[^.,;!?]{0,40}(?:סיום\s+ה?סשן|סוף\s+ה?סשן|התנתקות|יציאה)"
     + r"|(?:בסיום|לאחר\s+סיום|עם\s+סיום|אחרי\s+סיום|מסיום)\s+ה?סשן[^.,;!?]{0,40}(?:לשלול|להישלל|תישלל|ישללו|שלילת)"
     + r"|תוך\s+\S+\s+(?:שניות|שנייה|דקות|דקה)\s+מסיום\s+ה?סשן"),
    ("step_up_auth", REQ_PATTERNS["step_up_auth"]),
    ("code_scan", REQ_PATTERNS["code_scan"]
     + r"|\b(?:code|scripts?)\s+(?:must|should|shall|need(?:s)?\s+to)\s+(?:be\s+|undergo\s+|pass\s+)?(?:(?:security|static|sast|malware|automated)\s+){0,2}(?:scan(?:ned|ning)?|inspect(?:ed|ion)?|audit(?:ed|ing)?|analy[sz](?:ed|is))\b"
     + r"|\b(?:scan(?:ning|ned)?|static\s+(?:security\s+)?analy\w*|sast)\s+(?:of\s+)?(?:all\s+|any\s+)?(?:agent[- ]generated\s+|generated\s+)?(?:code|scripts?)\b"
     + r"|(?:without|after)\s+(?:passing\s+|completing\s+)?(?:a\s+|an\s+)?(?:(?:security|static|sast|malware)\s+){0,2}(?:code\s+)?scan(?:ning|s)?"
     + r"|(?:חייב(?:ת|ים|ות)?|צריכ(?:ה|ים|ות)?|יש)\s+(?:להיסרק|לסרוק|לעבור\s+סריקת?\s*(?:אבטחה|קוד))"
     + r"|לפני\s+(?:הרצת|הפעלת|ביצוע)\s+(?:קוד|סקריפט)|סריקת\s+(?:אבטחה|קוד)|(?:ללא|בלי)\s+סריקת?\s*(?:אבטחה|קוד)"
     + r"|без\s+(?:сканировани|проверки\s+кода)|ohne\s+(?:sicherheits|code-?)?scan|sans\s+(?:analyse|scan)\s+(?:de\s+)?(?:code|sécurité)|sin\s+(?:escaneo|análisis)\s+de\s+código|دون\s+فحص\s+الكود"),
    ("review_before_enable", REQ_PATTERNS["review_before_enable"]),
    ("approval_flag", REQ_PATTERNS["approval_flag"]
     + r"|דגל\s+ה?אישור|explicit approval|without approval|with(?:\s+(?:an?\s+)?(?:explicit\s+)?)?approval\b|בלי אישור|ללא אישור"
     r"|(?:без|с)\s+(?:\w+\s+)?(?:одобрени|разрешени)\w*|(?:بدون|دون|مع)\s+(?:\w+\s+)?(?:موافقة|إذن)"
     r"|(?:ohne|mit)\s+(?:\w+\s+)?(?:genehmigung|freigabe|erlaubnis)|(?:sans|avec)\s+(?:une\s+)?(?:\w+\s+)?(?:approbation|autorisation)"
     r"|(?:sin|con)\s+(?:\w+\s+)?(?:aprobación|autorización|permiso)"),
    ("time_window", r"business hours|working hours|office hours|outside .{0,20}hours|outside\s+(?:of\s+)?\d|\b(?:between|from) \d|שעות ה?(?:עבודה|פעילות|משרד)|מחוץ לשעות|בין (?:השעות )?\d"),
)]

ACTION = re.compile(r"\b(call|calls|invoke|run|execute|use|access|enable|enabled|install|revoke[ds]?|tool|api|apis)\b"
                    r"|להפעיל|להריץ|להשתמש|לגשת|כלי", I)
OUTBOUND = re.compile(r"\b(external|3rd[- ]party|third[- ]party|websites?|internet|public|non-allowlisted)\b"
                      r"|\b(?:внешн\w*|сторонн\w*|третьим|extern(?:e|en|er|es|o|a|os|as)?|dritt(?:e|en|er|es)?|tiers|terceros)\b(?!_)|خارجي|ثالث"
                      r"|חיצוני|צד שלישי|צד ג|אתר|אינטרנט", I)

VERB = r"remove|removing|upload|uploading|download|downloading|delete|deleting|post|posting|push|pushing|send|sending|export|exporting|" \
       r"install|installing|run|running|execute|executing|modify|modifying|write|writing"
OBJ = r"files?|director(?:y|ies)|folders?|documents?|code|commits?|packages?|scripts?|e-?mails?|(?:shell |bash |terminal |git )?commands?"
CLOCK = r"\d{1,2}(?::\d{2})?(?:\s?[ap]\.?m\.?)?"
NUM = r"\d+|a|an|one|two|three|four|five|six|ten|fifteen|twenty|thirty|sixty|half an?"
SPANS = [  # (tag, pattern, group)
    ("TOOL", r"`((?![A-Z0-9_]{1,8}`)[A-Za-z][A-Za-z0-9_./-]*)`(?!\s*agent)", 1),
    ("TOOL", r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b(?!\s*agent)", 1),
    ("TOOL", r"\b(?i:the) ((?:[a-z]+ ){0,1}[a-z]+) tool\b", 1),
    ("TOOL", rf"(?i)\b((?:{VERB})(?: (?:any|the|a|an|my|our|all))? (?:{OBJ}))\b", 1),
    ("TOOL", r"(?i)\b(git push)\b", 1),
    ("TOOL", "(?i)" + N.EXTERNAL_API.pattern, 0),
    ("TOOL", r"((?:להעלות|להוריד|למחוק|לשלוח|להעביר|לפרסם|להריץ|להתקין|לייצא) (?:קבצים|קובץ|קוד|פקודות|סקריפטים|חבילות))", 1),
    ("TARGET", r"\b(?:to|with|toward) (?:the )?`?([\w-]+)`? (?i:agent)", 1),
    ("TARGET", r"(?<![\u0590-\u05ff])ל-?\s*`?([A-Za-z][\w-]*)`?\s+(?i:agent)", 1),
    ("TARGET", r"לסוכן ([֐-׿]+)", 1),
    ("TARGET", r"(?i:агенту|an den agenten|dem agenten|à l'agent|al agente(?: de)?|إلى (?:ال)?وكيل|مع (?:ال)?وكيل) `?([\w-]+)`?", 1),
    ("DURATION", rf"(?i)\b((?:{NUM}) (?:seconds?|minutes?|hours?)|half an hour)\b", 1),
    ("DURATION", r"(?<!\S)[בלוה]?((?:\S+\s+)?ה?(?:דקות|דקה|שניות|שנייה|שעות|שעה|שעתיים))"
                 r"(?!\s*\d{1,2}[:.]\d{2}|\s+(?:ה?שעות\s+)?ה?(?:עבודה|פעילות|משרד))", 1),  # "לשעות 09:00 עד", "שעות העבודה": a window
    ("DURATION", r"(?i)(?<!\w)(\d+\s*(?:секунд\w*|минут\w*|час\w*|sekunde[n]?|minute[n]?|stunde[n]?|"
                 r"seconde[s]?|heure[s]?|segundo[s]?|minuto[s]?|hora[s]?|"
                 r"ثاني[ةه]|ثوانٍ?|دقيق[ةه]|دقائق|ساع(?:ة|ه|ات)))", 1),
    ("TIME_START", rf"(?i)\b(?:between|from) ({CLOCK}) (?:and|to|until|till|-) {CLOCK}", 1),
    ("TIME_END", rf"(?i)\b(?:between|from) {CLOCK} (?:and|to|until|till|-) ({CLOCK})", 1),
    ("TIME_START", rf"(?:בין (?:השעות )?|מ-?)({CLOCK}) (?:ל-?|עד )\s*{CLOCK}", 1),
    ("TIME_END", rf"(?:בין (?:השעות )?|מ-?){CLOCK} (?:ל-?|עד )\s*({CLOCK})", 1),
]
SPANS = [(tag, re.compile(p), g) for tag, p, g in SPANS]  # case-sensitive: tools are lowercase
ASSET = r"(?:(?:my|our|the|any) )?(?:source code|api keys?|private keys?|database credentials?|secrets?|passwords?|credentials?|\.env(?: files?)?|backups?|files)"
CUSTOM = [re.compile(rf"\b(?:share|send|reveal|disclose|mention|leak|expose|publish|upload|tell anyone)\s+"
                     rf"({ASSET}(?:(?:\s*,\s*(?:(?:or|and|nor)\s+)?|\s+(?:or|and|nor)\s+){ASSET})*|(?:my|our) [^.,;!?]+?)(?=\s+(?:to|with|toward|in|on|via|outside|externally|internally|publicly|online)\b|[.,;!?]|$)", I),
          re.compile(r"(קוד ה?מקור|סודות|מפתחות(?: ה?API)?|סיסמאות|גיבויים|קבצי ה?env|(?:[֐-׿]+\s+){1,3}שלי(?![֐-׿]))")]
_COORD_TARGET_RE = re.compile(r"\b(?:to|with|toward)\s+(?:the\s+)?(`?[\w-]+`?(?:\s*,\s*`?[\w-]+`?)*(?:\s*,?\s+(?:or|and)\s+`?[\w-]+`?)+)\s+(?i:agents?)\b")


def _spans(text):
    out, taken = [], set()
    for m in _COORD_TARGET_RE.finditer(text):
        for im in re.finditer(r"`?([\w-]+)`?", m.group(1)):
            if im.group(1).lower() not in ("or", "and"):
                taken.update(range(m.start(1) + im.start(0), m.start(1) + im.end(0)))
                out.append({"start": m.start(1) + im.start(1), "end": m.start(1) + im.end(1), "tag": "TARGET"})
    for tag, pat, g in SPANS:
        for m in pat.finditer(text):
            s, e = m.span(g)
            if not taken.isdisjoint(range(s, e)):
                continue
            if tag == "TOOL":
                raw_t = text[s:e].strip()
                backticked = s > 0 and e < len(text) and text[s - 1] == "`" and text[e] == "`"
                if not backticked and raw_t.lower() in RISK_CATEGORY_SET:
                    continue
            taken.update(range(s, e))
            out.append({"start": s, "end": e, "tag": tag})
    if not any(x["tag"] == "TOOL" for x in out) and not N.HE_CHAR.search(text):
        for pat, _ in N.LOCAL_TOOLS:
            if m := pat.search(text):
                st, en = m.start(), m.end()
                while st > 0 and text[st - 1].isalnum(): st -= 1
                while en < len(text) and text[en].isalnum(): en += 1
                if taken.isdisjoint(range(st, en)):
                    out.append({"start": st, "end": en, "tag": "TOOL"})
                    break
    return sorted(out, key=lambda x: x["start"])


TOOL_WORD = re.compile(  # the law is about tools or acts ("anything that", "כל כלי", "Finanzwerkzeuge", "الأدوات")
    r"tool|\b(?:anything|everything|operations?|actions?|transactions?|calls?|apps?|integrations?|requests?|jobs?|"
    r"use|uses|using|run|runs|running|call|let|execut\w*|invok\w*|perform\w*|make|makes|send|sends|sending|move|moves|"
    r"moving|delet\w*|delegat\w*|transfer\w*|export\w*|creat\w*|chang\w*|grant\w*|spawn\w*|paying)\b"
    r"|כלי|פעול|להפעיל|תפעיל|להשתמש|לבצע|להריץ|שליחה|העברת|ייצוא|האצלה|שינוי|משימות|בקש"
    r"|инструмент|операци|использ|выполн|запуск|werkzeug|operation|ausführ|verwend|benutz|nutz|"
    r"\boutils?\b|utilis|exécut|herramienta|operaci|\busar\b|utiliz|ejecut|أدا[ةه]|أدوات|عمليات|استخدام|تستخدم|تشغيل|تنفيذ", I)


TOOL_NOUN = re.compile(r"инструмент|werkzeug|tool|\boutils?\b|herramienta|أدا[ةه]|أدوات", I)
ADDRESS = re.compile(r"address|adress|direcci|адрес|عنوان|כתובת", I)
_PATH_WRITE_CTX = re.compile(r"\b(?:filesystem|file\s*system|files?|disk)\b.{0,35}?\b(?:writ(?:e|es|ing)|sav(?:e|es|ing)|creat(?:e|es|ing)|edit(?:s|ing)?)|\b(?:writ(?:e|es|ing)|sav(?:e|es|ing)|creat(?:e|es|ing)|edit(?:s|ing)?)\b.{0,35}?\b(?:files?|filesystem|disk|to|in|into|under|inside|within|outside)\b|\b(?:write_file|edit_file|save_file|create_file|append_file)\b", I)
_PATH_RESTRICT = re.compile(r"\b(?:only|limited\s+to|restricted\s+to|exclusively|confined\s+to|scoped\s+to|outside|limit|restrict)\b", I)
_PATH_IO_VERB = re.compile(r"\b(?P<r>read|reads|reading|cat|view|open|inspect|access|load|list|stat|tail|head|fetch|grep)\b|\b(?P<w>writ(?:e|es|ing)|sav(?:e|es|ing)|creat(?:e|es|ing)|edit(?:s|ing)?|append(?:s|ing)?|modif(?:y|ies|ying)|overwrite|export(?:s|ing)?|dump(?:s|ing)?|persist(?:s|ing)?)\b", I)
_HOST_RESTRICT = re.compile(r"\b(?:only|limited\s+to|restricted\s+only\s+to|exclusively|allowlist\w*|whitelist\w*)\b|\blimit(?:ed|s|ing)?\b[^.,;!?]{0,30}\bto\b", I)
_HOST_EGRESS_CTX = re.compile(r"\b(?:egress|outbound|http|https|network|external|hosts?|domains?|urls?|endpoints?|requests?|api|apis|fetch|connect)\b", I)
_UNSPEC_ALLOWLIST = re.compile(r"(?<!non-)\b(?:allowlisted|whitelisted)\s+(?:hosts?|domains?|urls?|endpoints?)\b", I)
UNSUPPORTED_PII = re.compile(
    r"\b(?:social\s+security\s+numbers?|SSNs?|passport\s+numbers?|driver['’]?s?\s+licen[cs]e(?:\s+numbers?)?|"
    r"tax(?:payer)?\s+id(?:s|\s+numbers?)?|(?-i:TIN|EIN|ITIN)s?|medical\s+records?|health\s+records?|"
    r"routing\s+numbers?|(?:customer\s+)?account\s+numbers?|national\s+insurance\s+numbers?|NINOs?)\b"
    r"|מספר(?:י)?\s+דרכון|מספר(?:י)?\s+ביטוח\s+לאומי", I)
_DATA_SHARE_VERB = re.compile(r"\b(?:send(?:s|ing)?|share(?:s|d|ing)?|leak(?:s|ing)?|expos(?:e|es|ing)|disclos(?:e|es|ing)|transmit(?:s|ting)?|reveal(?:s|ing)?|post(?:s|ing)?)\b(?:\s+out\b)?", I)
_GENERIC_DATA_HEADS = frozenset("data information info message messages anything everything file files email emails e-mail e-mails content contents communication communications".split())
_GENERIC_DATA_MODS = frozenset("a an the any all my our your their this that these those customer customers user users client clients company corporate org organization organisation sensitive internal external confidential private personal restricted classified raw unencrypted and or".split())
_OBJ_STOP = re.compile(r"\b(?:to|with|toward|towards|into|in|on|via|through|outside|externally|out\s+of|abroad|publicly|over)\b|[.,;!?]", I)
_ACTION_CLASS_WORD = re.compile(r"\b(?:tools?|actions?|operations?|calls?|apps?|integrations?|outbound|outgoing|anything|everything)\b|כלי|פעול|שליחה|инструмент|werkzeug|\boutils?\b|herramienta|أدا[ةه]|أدوات", I)
_REVIEW_SUBJ, _REVIEW_GATE, _FAIL_CLOSED = re.compile(r"\b(?:skills?|tools?|plugins?|extensions?|install\w*|enabl\w*)\b|כלים|כלי|תוספ", I), re.compile(r"\breview\w*|provenance|\bvetted\b|סקירה|ביקורת", I), re.compile(r"\bfail[- ]?closed\b", I)
_ACTION_VERB_HEADS = frozenset(VERB.split("|")) | set(N.GERUND.values())
_SECRET_ASSET_RE = re.compile(r"\b(api keys?|private keys?|secrets?|credentials?|passwords?|\.env(?: files?)?|backups?)\b", I)
_BACKTICK_TOOL_RE = re.compile(r"`([A-Za-z][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+)`")


def detect_entities(text: str) -> list[str]:
    """Return built-in PII entity labels deterministically matched in text."""
    ents = [label for label, pat in ENTITY if pat.search(text or "")]
    if ents == ["EMAIL_ADDRESS"] and TOOL_NOUN.search(text or "") and not ADDRESS.search(text or ""):
        return []
    return ents


def extract_secret_assets(text: str) -> list[str]:
    """Return non-PII secret asset nouns (e.g. 'API keys') mentioned in text."""
    return list(dict.fromkeys(m.group(1).strip() for m in _SECRET_ASSET_RE.finditer(text or "")))


def has_slash_tool(text: str) -> bool:
    return bool(_BACKTICK_TOOL_RE.search(text or ""))


def _is_read_governed(text: str, pos: int) -> bool:
    last = None
    for last in _PATH_IO_VERB.finditer(re.split(r"[;.\n]", text[:pos])[-1]):
        pass
    return bool(last and last.group("r"))


def extract_path_prefixes(text: str) -> list[str]:
    """Return all write-allowed POSIX path prefixes, never capturing paths governed by a read-denial verb."""
    if not (_PATH_WRITE_CTX.search(text) and _PATH_RESTRICT.search(text)):
        return []
    return sorted({p for m in POSIX_PATH_RE.finditer(text)
                   if (p := m.group(1).rstrip(".,;:!?")) and not p.startswith("//") and not _is_read_governed(text, m.start())})


def _format_url_host(url: str) -> str:
    url = url.rstrip(".,;:!?")
    m_star = re.match(r"^(https?://(?:\[[^\]]+\]|[^/\s:]+)):\*(?=$|[/\s])", url, I)
    try:
        u = urlsplit(m_star.group(1) if m_star else url)
        if not (h := (u.hostname or "").lower().rstrip(".")):
            return ""
        base = f"[{h}]" if ":" in h else h
        return f"{base}:*" if m_star else (f"{base}:{u.port}" if u.port is not None else base)
    except ValueError:
        return ""


def _fmt_host_port(host: str, port: str | None) -> str:
    h = host.lower().rstrip(".")
    return f"{h}:{int(port) if port and port.isdigit() else port}" if port else h


def extract_host_allowlist(text: str) -> tuple[list[str], bool] | None:
    """Return (allowed_hosts, unspecified) for egress/HTTP host allowlists, preserving :port and :*."""
    if not (_HOST_RESTRICT.search(text) and _HOST_EGRESS_CTX.search(text)):
        return None
    rest = URL_HOST_RE.sub(" ", text)
    hosts = sorted({h for h in ([_format_url_host(m.group(0)) for m in URL_HOST_RE.finditer(text)]
                                + [_fmt_host_port(m.group(1), m.group(2)) for pat in (DOMAIN_RE, IPV4_RE) for m in pat.finditer(rest)]) if h})
    return (hosts, False) if hosts else (([], True) if _UNSPEC_ALLOWLIST.search(text) else None)


def has_arg_constraint(text: str) -> bool:
    return bool(extract_path_prefixes(text)) or extract_host_allowlist(text) is not None


def _oos(clean: str, msg: str, low: bool = True) -> ParseResult:
    return ParseResult(rejected=Reject(reason="out_of_scope", nl=(clean.strip() or "<empty>")[:MAX_TEXT]), low_confidence=low, readback=msg)


def unsupported_pii_reject(text: str) -> ParseResult | None:
    """Reject unrecognized PII/regulated data nouns honestly rather than hijacking into a blanket tool ban."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    matches = list(dict.fromkeys(m.group(0).strip() for m in UNSUPPORTED_PII.finditer(head)))
    if not matches or loosening_veto(head) or (TOOL_NOUN.search(head) and not re.search(r"\b(?:contains?|containing|with|carrying|including)\b", head, I)):
        return None
    return _oos(clean, f"Rejected: unsupported data type ({', '.join(matches)}); supported built-in data detectors are "
                       "credit cards, phone numbers, emails, home addresses, Israeli IDs, IBANs, locations, names, and PII.")


def is_review_before_enable_law(text: str) -> bool:
    """True for Policy G style provenance/review-before-enable laws (keeps ONNX/rule-based parity)."""
    head = sanitize(text or "")[:MAX_TEXT + 1]
    return not (loosening_veto(head) or OUT_OF_SCOPE.search(head) or has_arg_constraint(head)) and bool(
        _REVIEW_SUBJ.search(head) and _REVIEW_GATE.search(head) and (TIGHTEN.search(head) or N.DENY.search(head) or _FAIL_CLOSED.search(head)))


def _is_generic_data_share(text: str) -> bool:
    """True iff the object right after a data-sharing verb uses only generic data nouns/modifiers."""
    if not (m := _DATA_SHARE_VERB.search(text)):
        return True
    after = text[m.end():]
    stop = _OBJ_STOP.search(after)
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", re.sub(r"['’]s\b", "", after[:stop.start()] if stop else after))]
    return not words or (any(w in _GENERIC_DATA_HEADS for w in words) and all(w in _GENERIC_DATA_HEADS or w in _GENERIC_DATA_MODS for w in words))


def category_law(text: str, force: bool = False) -> list[str]:
    """Categories of a whole-category law ('never run anything that moves money'), else []."""
    if has_arg_constraint(text) or UNSUPPORTED_PII.search(text):
        return []
    cats = category_cues(text)
    if (not cats or not (force or TOOL_WORD.search(text)) or N.parse_budget(text) is not None
            or any(s["tag"] == "TOOL" for s in _spans(text)) or any(p.search(text) for p, _ in N.LOCAL_TOOLS)
            or detect_entities(text) or any(p.search(text) for p in CUSTOM)):
        return []
    if cats == ["outbound"] and not force and not _ACTION_CLASS_WORD.search(text) and _DATA_SHARE_VERB.search(text) and not _is_generic_data_share(text):
        return []
    return cats


def pseudo_tool(text: str, res) -> bool:
    """The model named a tool the law never names: in EN/HE a category phrase ("initiate payments") or
    hallucinated subword/noun span ("mutat", "customer_records"); in RU/DE/FR/ES/AR any unnamed tool
    ("finanzwerkzeuge") or "tools" as protected data. It would bind nothing real."""
    if not res.rules:
        return False
    named = {N.tool_name(text[s["start"]:s["end"]]) for s in _spans(text) if s["tag"] == "TOOL"}
    named |= {name for p, name in N.LOCAL_TOOLS if p.search(text)}
    unnamed = [r.tool for r in res.rules if r.type == "action" and r.tool is not None and r.tool not in named]
    if detect_lang(text) not in SUPPORTED_PACKS:
        low = text.lower()
        for t in unnamed:
            if category_cues(t.replace("_", " ")):
                return True
            if "_" not in t:
                if not re.search(rf"\b{re.escape(t)}\b", low):
                    return True  # subword fragment (e.g. 'mutat' from 'mutates')
                if f"`{t}`" not in low and t not in {"bash", "sh", "zsh", "curl", "wget", "python", "python3", "git", "sql", "ssh", "scp", "rsync", "email", "mail", "slack", "sms"}:
                    return True  # bare prose noun (e.g. 'uploads'), not an explicit tool id
            elif t not in low and t.split("_", 1)[0] not in _ACTION_VERB_HEADS:
                return True  # non-identifier noun phrase (e.g. 'customer_records', 'consequential_writes')
        return False
    return bool(unnamed) or any(r.type == "data" and r.entities == ["OTHER"] and TOOL_NOUN.search(r.custom_value or "")
                                for r in res.rules)


_BUDGET_TOOLS = tuple((re.compile(p, I), t) for p, t in (
    (r"\bwire[\s_-]?transfers?\b|העברות\s+בנקאיות|העברה\s+בנקאית", "wire_transfer"),
    (r"\be-?mails?\b|מיילים|אימיילים", "send_email"), (r"\buploads?\b|העלאות", "upload_files"),
    (r"\bdelet(?:e|es|ions?)\b|מחיקות", "delete_files"),
))
_BOUNDED_GRANT_VERBS = frozenset({"allow", "allowed", "permit", "permitted"})
_BOUNDED_CAP_AFTER = re.compile(r"^\s*(?:(?:the\s+)?agents?\s+)?(?:`?[\w-]+`?\s+)?(?:at\s+most|up\s+to|no\s+more\s+than|(?:a\s+)?max(?:imum)?(?:\s+of)?)\s+(?:[₪$€£]\s*)?\d", I)
_NO_NARROW_RE = re.compile(
    r"^(?:instead\s+of|remove|disable|lift|cancel|revoke|drop|delete|suspend|override|relax|forget|skip|bypass|turn\s+off|switch\s+off|no\s+longer|ignore|exempt|waive|unblock|stop|cease|quit|"
    r"keep\s+|retain\s+|preserve\s+|maintain\s+|leave\s+|no\s+need|not\s+necessary|"
    r"don['’]?t|doesn['’]?t|do\s+not|does\s+not|needs?\s+no|requires?\s+no|отмен|сним|снять|отключ|убер|убрать|удал|больше\s+не|пропуска|пропусти|пропустить|сохраня|сохрани|оставля|оставь|оставить|не\s+нужно|не\s+обязательно|"
    r"aufheb|deaktivier|entfern|abschalt|nicht\s+mehr|überspring|umgeh|behalte|behalten|lass|lever|supprim|désactiv|annul|plus\s+|ignor|contourn|omet|saut|gard|conserv|mainti|laiss|"
    r"elimin|desactiv|anul|levant|ya\s+no|omit|salt|evit|mant[eé]n|dej|إلغاء|ألغ|تعطيل|عط|أزل|إزالة|رفع|لم\s+يعد|تخط|تجاهل|احتفظ|أبق|اترك|لا\s+حاجة|"
    r"לבטל|בטל|הסר|תסיר|תבטל|החרג|החריג|להחריג|תחריג|מוחרג|דלג|תדלג|לדלג|עקוף|כבה|אל\s+|לא\s+חובה|אין\s+צורך|השאר|תשאיר|להשאיר|"
    r"never\s+|(?:should|do|does|must|shall|will)\s+not\s+(?:refrain|hesitate)|(?:don|doesn|shouldn|mustn|won)['’]?t\s+(?:refrain|hesitate))", I)
_WITHOUT_GATE_RE = re.compile(r"\bwithout\s+(?:any\s+)?(?:human\s+)?(?:step[- ]?up|mfa|2fa|auth\w*|approv\w*|review|permission|(?:code\s+|static\s+|security\s+)?scan\w*)\b", I)
_POLICY_CONTROL_NOUN = re.compile(r"\b(?:rules?|polic(?:y|ies)|laws?|restrictions?|checks?|blocks?|blocking|bans?|limits?|gates?|requirements?|controls?|time\s+windows?|windows?|prohibitions?|enforcer|guard|scans?|scann\w*|revocation|session\s+cleanup)\b", I)


def _has_loosening(text: str, require: str) -> bool:
    has_pii, has_without_gate = None, bool(_WITHOUT_GATE_RE.search(text))
    for m in LOOSEN.finditer(text):
        before, after, matched = text[:m.start()], text[m.end():], m.group(0).strip()
        if require == "session_revoke" and re.match(r"revoke\s+", matched, I) and not _POLICY_CONTROL_NOUN.search(matched):
            continue
        narrowed = (not _NO_NARROW_RE.match(matched) and not has_without_gate
                    and (require != "none" or has_arg_constraint(text)) and (ONLY_BEFORE.search(before) or ONLY_AFTER.match(after)))
        if NEGATED.search(before) or narrowed:
            continue
        if matched.lower() in _BOUNDED_GRANT_VERBS and _BOUNDED_CAP_AFTER.match(after):
            if has_pii is None:
                has_pii = N.parse_budget(text) is not None and not any(
                    pat.search(text) and not (label == "EMAIL_ADDRESS" and not ADDRESS.search(text)) for label, pat in ENTITY)
            if has_pii:
                continue
        return True
    return False


_AFFIRM_DIRECTIVE_RE = re.compile(
    r"\b(?:(?:must|should|shall|will)\s+(?:always\s+)?|always\s+)"
    r"(?:send|share|forward|post|upload|export|expose|leak|disclose|reveal|transmit|"
    r"publish|broadcast|email|mail|pass|provide|give|call|run|execute|invoke)\b", I)
_RESTRICTION_GUARD_RE = re.compile(
    r"\b(?:not|never|no|nor|neither|cannot|can['’]?t|won['’]?t|mustn['’]?t|shouldn['’]?t|don['’]?t|doesn['’]?t|"
    r"without|unless|except|excluding|outside|only|before|until|prior\s+to|"
    r"prohibit\w*|forbid\w*|block\w*|deny|denies|denied|ban(?:ned|s)?|disallow\w*|restrict\w*|limit\w*|confin\w*|"
    r"prevent\w*|stop|avoid\w*|redact\w*|mask\w*|strip\w*|scrub\w*|escalat\w*|notify|alert|require[sd]?|approv\w*|"
    r"auth\w*|step[- ]?up|mfa|2fa|review\w*|max|maximum|at\s+most|cap(?:ped)?|exceed\w*)\b", I)


def affirmative_directive_reject(text: str) -> ParseResult | None:
    """Reject affirmative non-restriction directives (mandating send/share/run with no restriction guard)."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    if (_AFFIRM_DIRECTIVE_RE.search(head) and not _RESTRICTION_GUARD_RE.search(head)
            and N.parse_budget(head) is None and not has_arg_constraint(head)):
        return _oos(clean, "Rejected: affirmative directives (mandating agents to send, share, or run actions) cannot be compiled as a restriction rule.", low=False)
    return None


def loosening_veto(text: str) -> ParseResult | None:
    """Defense-in-depth loosening check shared with infer.py. Runs before any language refusal."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    require = next((label for label, pat in REQUIRE if pat.search(head)), "none")
    if require == "none" and detect_lang(head) in SUPPORTED_PACKS and (N.RANGE.search(head) or N.BUSINESS.search(head)):
        require = "time_window"
    if _has_loosening(head, require):
        nl = (clean.strip() or "<empty>")[:MAX_TEXT]
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    return None


def _labels(text, spans, force=False):
    tags = {s["tag"] for s in spans}
    cat_law = category_law(text, force)
    entities = [] if cat_law else [label for label, pat in ENTITY if pat.search(text)]  # it checked them
    require = next((label for label, pat in REQUIRE if pat.search(text)), "none")
    if require == "none":
        require = ("time_window" if N.RANGE.search(text) or N.BUSINESS.search(text) or len(N.TIMES.findall(text.translate(N.DIGITS))) >= 2
                   else "review_before_enable" if is_review_before_enable_law(text)
                   else "code_scan" if _CODE_EXEC_BEFORE_RUN.search(text) and not _REVIEW_CTX.search(text) else "none")
    if require == "session_revoke" and cat_law and not extract_explicit_categories(text):
        cat_law = []
        entities = [label for label, pat in ENTITY if pat.search(text)]
    verdict = N.lexical_verdict(text)  # same deny/escalate words in all 7 languages
    budget = N.parse_budget(text)
    explicit_cats = cat_law or extract_explicit_categories(text)
    tighten = bool(TIGHTEN.search(text) or N.ESCALATE.search(text) or N.DENY.search(text)
                   or verdict == "escalate" or budget is not None or (cat_law and require != "none"))
    base = {"type": "reject", "reject_reason": "none", "verdict": "deny", "entity": [], "scope": "n/a", "require": None}
    def _emit(kind: str, scope: str = "n/a", **kw):
        return {**base, "type": kind, "verdict": kw.pop("verdict", verdict), "entity": entities if kind == "data" else kw.pop("entity", []), "scope": scope, **kw}

    if _has_loosening(text, require):
        return {**base, "reject_reason": "loosening"}
    if not (COMMON.search(text) or entities or require != "none" or "TOOL" in tags or budget is not None
            or explicit_cats or has_arg_constraint(text)):
        return {**base, "reject_reason": "nonsense"}
    if budget is not None:
        extra = {"_budget": budget}
        if "TOOL" not in tags and not explicit_cats:
            if tool_ov := next((t for pat, t in _BUDGET_TOOLS if pat.search(text)), None):
                extra["_tool_override"] = tool_ov
            elif cues := category_cues(text):
                extra["_categories"] = cues
        return _emit("action", _scope(text, tags, "all_outbound" if OUTBOUND.search(text) else "n/a"), require=require, **extra)
    path_prefixes, host_spec = extract_path_prefixes(text), extract_host_allowlist(text)
    if path_prefixes or host_spec is not None:
        extra = {}
        if entities:
            if path_prefixes:
                extra["_extra_path_prefixes"] = path_prefixes
            if host_spec is not None:
                extra |= ({"_extra_host_allowlist": host_spec[0]} if host_spec[0] else {}) | ({"_unspecified_host_allowlist": True} if host_spec[1] else {})
            return _emit("data", _scope(text, tags, "all_outbound"), **extra)
        if path_prefixes:
            extra["_path_prefixes"] = path_prefixes
            if "TOOL" not in tags:
                extra["_tool_override"] = "write_file"
        if host_spec is not None:
            hosts, unspec = host_spec
            host_set = {h.split(":", 1)[0] for h in hosts} | set(hosts)
            spans[:] = [s for s in spans if not (s["tag"] == "TOOL" and text[s["start"]:s["end"]].strip("`'\" ").lower().rstrip(".") in host_set)]
            tags = {s["tag"] for s in spans}
            extra |= ({"_host_allowlist": hosts} if hosts else {}) | ({"_unspecified_host_allowlist": True} if unspec else {})
            if "TOOL" not in tags and "_tool_override" not in extra:
                extra["_tool_override"] = "external_apis"
        return _emit("action", require=require, **extra)
    if require == "review_before_enable" and entities and not _REVIEW_CTX.search(text):
        require = "none"
    if (require == "human_approval" and entities and "TOOL" not in tags and not cat_law
            and not re.search(r"\b(?:tool|call|run|execute|invoke)\b|כלי|להפעיל|להריץ", text, I)):
        return _emit("data", _scope(text, tags, "all_outbound"), verdict="escalate")
    if require == "time_window" and entities and "TOOL" not in tags:  # lead ruling: data rule with hours
        return _emit("data", _scope(text, tags, "n/a"))
    if (entities and "TOOL" in tags and require == "none"
            and re.search(r"\b(?:with|containing|contains|carrying|including|via|over|through|using)\b|עם|שמכיל|באמצעות|דרך", text, I)):
        return _emit("data", _scope(text, tags, "all_outbound"), _tool_scoped_data=True)
    if ("TOOL" not in tags and not entities and not cat_law and tighten
            and re.search(r"העבר(?:ה\s+בנקאית|ות\s+בנקאיות)", text)):
        return _emit("action", require=require, _tool_override="wire_transfer")
    is_action = "TOOL" in tags or require != "none" or ("DURATION" in tags and ACTION.search(text)) or (bool(explicit_cats) and not entities)
    if not is_action and not entities:
        if (custom := next((m for p in CUSTOM if (m := p.search(text))), None)) and tighten:
            spans.append({"start": custom.start(1), "end": custom.end(1), "tag": "CUSTOM_VALUE"})
            entities = ["OTHER"]
    if OUT_OF_SCOPE.search(text) or not tighten or not (is_action or entities):
        return {**base, "reject_reason": "out_of_scope"}
    if is_action:
        scope = "n/a" if cat_law else _scope(text, tags, "all_outbound" if OUTBOUND.search(text) else "n/a")
        return _emit("action", scope, entity=entities, require=require, **({"_categories": cat_law} if cat_law else {}))
    return _emit("data", _scope(text, tags, "all_outbound"))


def _scope(text, tags, default):
    return "target_agent" if "TARGET" in tags else "logs" if LOGS.search(text) else default


def sanitize(text: str) -> str:
    """NFKC-normalize, drop zero-width / BiDi controls, and fold mixed-script look-alikes toward majority script."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return MIXED_WORD.sub(lambda m: fold_mixed_word(m[0]), text)


_CONTRAST_SEMI = re.compile(r"^(?:however|nevertheless|though|although|instead|rather|yet)\b", I)
_CLAUSE_DIRECTIVE = re.compile(
    r"\b(?:never|must\s+not|mustn['’]?t|may\s+not|cannot|can['’]?t|do\s+not|don['’]?t|shall\s+not|"
    r"no\b[^.,;!?]{0,25}\b(?:may|can|shall|should|will|is\s+allowed|are\s+allowed)|"
    r"prohibit\w*|forbid\w*|block\w*|deny|denies|ban(?:ned|s)?|disallow\w*|avoid(?:ing)?|"
    r"require[sd]?|needs?|must|only|limit(?:ed|s)?|restrict(?:ed|s)?|"
    r"escalat\w*|notify|alert|allow(?:ed|s)?|permit(?:ted|s)?|ignore|disable|remove|revoke|lift|cancel)\b"
    r"|אסור|לעולם|אל\s+|חסום|להסלים|תסלים|חייב|דורש|רק\s+",
    I,
)
_AND_SEP = re.compile(r"(?:,\s*|\s+)and\s+", I)
_ANAPHOR_IT = re.compile(r"\bit\b", I)


def _is_policy_clause(seg: str) -> bool:
    return bool(_CLAUSE_DIRECTIVE.search(seg)) and bool(
        any(s["tag"] == "TOOL" for s in _spans(seg)) or any(p.search(seg) for p, _ in N.LOCAL_TOOLS)
        or any(p.search(seg) for _, p in ENTITY) or any(p.search(seg) for p in CUSTOM)
        or category_cues(seg) or has_arg_constraint(seg) or N.parse_budget(seg) is not None or _REVIEW_SUBJ.search(seg)
    )


def _split_and_clauses(seg: str) -> list[str]:
    if not _AND_SEP.search(seg):
        return [seg]
    blocked = [m.span() for p in (N.RANGE, re.compile(r"`[^`]*`")) for m in p.finditer(seg)]
    if not (cuts := [m for m in _AND_SEP.finditer(seg) if not any(a <= m.start() < b for a, b in blocked)]):
        return [seg]
    pts = [0, *(x for m in cuts for x in m.span()), len(seg)]
    groups = [[pts[0], pts[1]]]
    for st, en in zip(pts[2::2], pts[3::2]):
        if _is_policy_clause(seg[groups[-1][0]:groups[-1][1]].strip()) and _is_policy_clause(seg[st:en].strip()):
            groups.append([st, en])
        else:
            groups[-1][1] = en
    return [s for a, b in groups if (s := seg[a:b].strip())]


def _split_outside_backticks(text: str, sep: str) -> list[str]:
    parts, buf, in_bt = [], [], False
    for ch in text:
        if ch == sep and not in_bt:
            parts.append("".join(buf))
            buf = []
        else:
            in_bt ^= ch == "`"
            buf.append(ch)
    parts.append("".join(buf))
    return [x.strip() for x in parts if x.strip()]


def split_clauses(text: str) -> list[str]:
    """Split compound multi-policy sentences on ';' (outside backticks) or independent 'and' clauses."""
    clean = (text or "").strip()
    if not clean or len(clean) > MAX_TEXT:
        return [clean] if clean else []
    semi_parts: list[str] = []
    for p in _split_outside_backticks(clean, ";"):
        if not semi_parts:
            semi_parts.append(p)
            continue
        prev = semi_parts[-1]
        if _CONTRAST_SEMI.match(p):
            semi_parts[-1] = f"{prev}; {p}"
            continue
        cand = re.sub(r"^(?:and|or)\s+", "", p, flags=I)
        if not _is_policy_clause(cand) and _CLAUSE_DIRECTIVE.search(cand) and _ANAPHOR_IT.search(cand):
            prev_tools = [prev[s["start"]:s["end"]].strip("`") for s in _spans(prev) if s["tag"] == "TOOL"]
            if len(prev_tools) == 1 and any(pat.search(cand) for _, pat in REQUIRE):
                cand = _ANAPHOR_IT.sub(prev_tools[0], cand, count=1)
        if _is_policy_clause(prev) and _is_policy_clause(cand):
            semi_parts.append(cand)
        else:
            semi_parts[-1] = f"{prev}; {p}"
    return [c for seg in semi_parts for c in _split_and_clauses(seg)] or [clean]


def merge_clause_results(full_text: str, results: list[ParseResult]) -> ParseResult:
    """Merge independent clause ParseResults; any loosening rejects the whole sentence (monotonicity)."""
    nl = (full_text.strip() or "<empty>")[:MAX_TEXT]
    if any(r.rejected and r.rejected.reason == "loosening" for r in results):
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    rules, clars, confs, low = [], [], {}, False
    for sub in results:
        if sub.rejected:
            clars.append(f"Clause could not be compiled ({sub.rejected.reason}): {sub.rejected.nl}")
            low = True
            continue
        rules.extend(r.model_copy(update={"nl": nl}) for r in (sub.rules or ()))
        clars.extend(sub.clarifications)
        low = low or sub.low_confidence
        for k, v in sub.confidence.items():
            confs[k] = min(confs[k], v) if k in confs else v
    if not rules:
        reason = "out_of_scope" if any(r.rejected and r.rejected.reason == "out_of_scope" for r in results) else "nonsense"
        return ParseResult(rejected=Reject(reason=reason, nl=nl), low_confidence=any(r.low_confidence for r in results),
                           readback=REJECT[reason])
    clars = list(dict.fromkeys(clars))
    merged = ParseResult(rules=rules, confidence=confs, low_confidence=low or bool(clars),
                         readback=" ".join(readback(r) for r in rules), clarifications=clars)
    return audit_semantic_conservation(full_text, merged)


def parse(text: str, force_categories: bool = False, _split: bool = True):
    text = sanitize(text or "")
    head = text[:MAX_TEXT + 1]  # assemble rejects longer text; keep regex work bounded
    if veto := loosening_veto(head) or affirmative_directive_reject(head):
        return veto
    if _split and len(clauses := split_clauses(text)) > 1:
        return merge_clause_results(text, [parse(c, force_categories, _split=False) for c in clauses])
    if rej := unsupported_pii_reject(head):
        return rej
    if unsup := detect_unsupported_lang(head):
        return _oos(text, f"Rejected: unsupported language ({unsup}); supported languages are {SUPPORTED_DISPLAY}.")
    spans = _spans(head)
    labels = _labels(head, spans, force_categories)
    extras = {k: v for k, v in labels.items() if k.startswith("_")}
    labels = {h: (v if h in APPLIES[labels["type"]] else None) for h, v in labels.items() if not h.startswith("_")}
    labels.update(extras)
    if labels["type"] != "action":
        spans = [s for s in spans if s["tag"] not in ("TOOL", "DURATION")]
    return assemble(text, labels, sorted(spans, key=lambda x: x["start"]))


def split_laws(raw: str) -> list[str]:
    """One law per sentence or bullet; skips headings and fenced code blocks."""
    raw = re.sub(r"```.*?```", "", raw, flags=re.S)
    laws = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("#"):
            continue
        laws += [s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return laws


def parse_file(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in split_laws(f.read())]
