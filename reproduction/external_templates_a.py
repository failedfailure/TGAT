"""English grammatical minimal pairs authored from construction rules."""


def pair(family, template, context, good, bad, rationale):
    return {
        "family": family,
        "template": template,
        "good": context.format(target=good),
        "bad": context.format(target=bad),
        "good_target": good,
        "bad_target": bad,
        "rationale": rationale,
    }


# Each subject contains an intervening noun of the opposite number. The three
# predicate columns respectively follow an inverted do, have, and be auxiliary.
PP_SUBJECTS = (
    ("printer beside the desks", "printers beside the desk", "need more paper", "stopped working", "unplugged yesterday"),
    ("clock above the doorways", "clocks above the doorway", "show the wrong time", "lost a minute", "reset this morning"),
    ("speaker near the windows", "speakers near the window", "make a buzzing sound", "emitted a loud buzz", "turned off yesterday"),
    ("camera above the entrances", "cameras above the entrance", "record at night", "failed again", "repaired last week"),
    ("heater near the benches", "heaters near the bench", "turn on automatically", "reached the safety limit", "switched off this morning"),
    ("lamp beside the armchairs", "lamps beside the armchair", "give off enough light", "stopped working", "moved last night"),
    ("sensor above the doors", "sensors above the door", "detect motion", "triggered an alarm", "covered with tape"),
    ("fan near the monitors", "fans near the monitor", "make so much noise", "begun to rattle", "put away yesterday"),
    ("radio near the toolboxes", "radios near the toolbox", "pick up that station", "lost the signal", "left on overnight"),
    ("bell above the counters", "bells above the counter", "ring at noon", "gone silent", "removed last spring"),
    ("sign beside the lockers", "signs beside the locker", "show the old logo", "fallen down", "painted yesterday"),
    ("scanner beside the trays", "scanners beside the tray", "read barcodes", "missed another label", "tested this morning"),
    ("key near the notebooks", "keys near the notebook", "open the storage room", "gone missing again", "found last night"),
    ("notice above the shelves", "notices above the shelf", "list the opening hours", "fallen off the wall", "posted last week"),
    ("switch below the panels", "switches below the panel", "control the hallway lights", "cracked the plastic casing", "replaced yesterday"),
    ("microphone beside the music stands", "microphones beside the music stand", "pick up footsteps", "stopped working", "connected before the concert"),
    ("pump near the tanks", "pumps near the tank", "run all night", "lost pressure", "cleaned last week"),
    ("fence beside the sheds", "fences beside the shed", "need a fresh coat of paint", "fallen onto the path", "damaged in the storm"),
    ("damp spot below the pipes", "damp spots below the pipe", "show through the paint", "reached the floor", "noticed yesterday"),
    ("router near the cabinets", "routers near the cabinet", "need an update", "lost power", "reset last night"),
    ("thermostat near the coat hooks", "thermostats near the coat hook", "read too high", "stopped responding", "checked yesterday"),
    ("exhaust vent above the stoves", "exhaust vents above the stove", "make a rattling noise", "begun to smell of smoke", "cleaned last night"),
    ("gate beside the garages", "gates beside the garage", "stick in wet weather", "been left unlocked", "locked at noon"),
    ("reflector next to the wheels", "reflectors next to the wheel", "need replacing", "lost some of the reflective coating", "replaced last week"),
)

RELATIVE_SUBJECTS = (
    ("technician who checks the meters", "technicians who check the meter", "work on Fridays", "missed another appointment", "called this morning"),
    ("florist who supplies the restaurants", "florists who supply the restaurant", "deliver on Sundays", "received the payment", "paid last week"),
    ("translator who reviews the manuals", "translators who review the manual", "take rush jobs", "finished the last review", "hired in January"),
    ("carpenter who repairs the cabinets", "carpenters who repair the cabinet", "bring extra screws", "inspected the damage", "paid yesterday"),
    ("inspector who visits the schools", "inspectors who visit the school", "file monthly reports", "submitted a report", "notified last week"),
    ("photographer who covers the matches", "photographers who cover the match", "work for the newspaper", "published the photographs", "invited to the reception"),
    ("driver who collects the parcels", "drivers who collect the parcel", "wear a uniform", "reached the depot", "delayed by the snow"),
    ("gardener who prunes the hedges", "gardeners who prune the hedge", "work year-round", "completed the trimming", "paid on Friday"),
    ("electrician who tests the generators", "electricians who test the generator", "have a spare key", "checked the wiring", "called yesterday"),
    ("editor who checks the captions", "editors who check the caption", "work from home", "seen the new layout", "copied on the email"),
    ("volunteer who sorts the donations", "volunteers who sort the donation", "stay until closing", "finished sorting everything", "trained last month"),
    ("guide who leads the tours", "guides who lead the tour", "speak Spanish", "met the group", "told about the detour"),
)


def auxiliary_pairs():
    for structure, rows in (("pp_modifier", PP_SUBJECTS), ("relative_modifier", RELATIVE_SUBJECTS)):
        for singular, plural, *predicates in rows:
            for (singular_aux, plural_aux), predicate in zip(
                (("does", "do"), ("has", "have"), ("was", "were")), predicates
            ):
                for number, subject, good, bad in (
                    ("singular", singular, singular_aux, plural_aux),
                    ("plural", plural, plural_aux, singular_aux),
                ):
                    for question_type in ("polar", "reason"):
                        if question_type == "polar":
                            context = f"{{target}} the {subject} {predicate}?"
                            good_target, bad_target = good.capitalize(), bad.capitalize()
                        else:
                            context = f"Why {{target}} the {subject} {predicate}?"
                            good_target, bad_target = good, bad
                        yield pair(
                            "inverted_auxiliary_agreement",
                            f"{question_type}_{singular_aux}_{structure}",
                            context,
                            good_target,
                            bad_target,
                            f"The inverted auxiliary agrees with the {number} subject head.",
                        )


# Effects may follow a degree adjective or a degree-marked nominal predicting
# the same result. The nominal complements are all plural or mass noun phrases.
RESULTS = (
    ("The storms were", "severe", "The coast experienced", "severe storms", ("several roads flooded", "the ferries stopped running", "the park closed early", "many flights were canceled")),
    ("The snowdrifts were", "deep", "The road crews faced", "deep snowdrifts", ("the buses could not get through", "the tracks disappeared", "some doors would not open", "the street stayed closed for days")),
    ("The waves were", "high", "The boat encountered", "high waves", ("water came over the bow", "the crew turned back", "the cargo shifted", "the passengers had to sit down")),
    ("The delays were", "long", "The rail service experienced", "long delays", ("many passengers requested refunds", "the platform filled up", "some people missed their connections", "the staff handed out water")),
    ("The stains were", "dark", "The carpet had", "dark stains", ("the cleaner could see them from the door", "the owner covered them with a rug", "they stood out in the photos", "the room looked untidy")),
    ("The flashes were", "bright", "The damaged cable produced", "bright flashes", ("the workers shielded their eyes", "people saw them through the windows", "the night guard came to investigate", "the camera overexposed the image")),
    ("The cracks were", "wide", "The pavement had", "wide cracks", ("weeds grew through them", "a bicycle wheel got stuck", "the city closed the sidewalk", "rainwater collected in them")),
    ("The instructions were", "vague", "The manual gave", "vague instructions", ("everyone interpreted them differently", "the team asked for clarification", "the installer called the manufacturer", "the workshop fell behind schedule")),
    ("The questions were", "difficult", "The exam contained", "difficult questions", ("several students left most of the test blank", "the average score fell sharply", "the students asked for more time", "almost nobody got full marks")),
    ("The gusts were", "strong", "The ridge experienced", "strong gusts", ("several tents blew away", "the hikers crouched behind a boulder", "the trail was closed", "a large branch snapped")),
    ("The fog was", "thick", "The harbor experienced", "thick fog", ("the lighthouse was barely visible", "the ferry waited offshore", "the pilot slowed down", "people heard the ship before they saw it")),
    ("The music was", "loud", "The cafe played", "loud music", ("the guests had to shout", "the neighbors complained", "the windows rattled", "the cashier could not hear the phone ring")),
    ("The air was", "dry", "The building had", "dry air", ("the wooden door frames started to shrink", "the staff bought a humidifier", "people kept reaching for water", "the plants needed more frequent watering")),
    ("The water was", "cold", "The spring contained", "cold water", ("the hikers dipped only their toes in", "the swimmers put on wetsuits", "the guide shortened the swim", "everyone wanted a towel immediately")),
    ("The smoke was", "dense", "The fire produced", "dense smoke", ("the far wall disappeared from view", "the building was quickly evacuated", "the streetlights were barely visible", "the firefighters switched on their lamps")),
    ("The coffee was", "strong", "The cafe served", "strong coffee", ("several customers added extra milk", "most regulars ordered small cups", "people could smell it from the sidewalk", "one customer diluted it with hot water")),
    ("The gravel was", "loose", "The trail had", "loose gravel", ("the runners slowed down", "one cyclist lost traction", "each step sent stones rolling downhill", "the hikers took the paved path back")),
    ("The mud was", "sticky", "The field had", "sticky mud", ("the players struggled to run", "a boot stayed behind in the ground", "everyone had to clean their shoes afterward", "the groundskeeper closed the field")),
    ("The lighting was", "dim", "The room had", "dim lighting", ("the guests used their phones to read the menu", "the photographs came out blurry", "people had trouble reading the signs", "a visitor asked for a lamp")),
    ("The fabric was", "thin", "The factory used", "thin fabric", ("the lining showed through", "the first sample tore during testing", "the seams needed reinforcement", "the garments dried in minutes")),
)

ADVERBIAL_RESULTS = (
    ("The nurse spoke", "softly", "The nurse spoke with", "softness", ("the patient leaned forward", "people in the hall could not hear", "the baby stayed asleep", "the recorder barely picked up her voice")),
    ("The rain fell", "steadily", "The rain fell with", "persistence", ("the buckets filled up", "the river rose overnight", "the picnic was called off", "the garden paths turned to mud")),
    ("The clerk typed", "quickly", "The clerk typed with", "speed", ("the form was ready in a minute", "the customer barely had time to sit down", "several typos slipped through", "the queue cleared sooner than expected")),
    ("The crowd cheered", "loudly", "The crowd cheered with", "volume", ("the announcer had to stop speaking", "people outside heard the noise", "the players looked toward the stands", "the referee blew the whistle again")),
    ("The ship rolled", "violently", "The ship rolled with", "force", ("chairs slid across the deck", "a plate fell from the table", "the passengers grabbed the rail", "the crew told everyone to sit down")),
    ("The technician tightened the bolts", "firmly", "The technician tightened the bolts with", "force", ("they stayed in place through the test", "the next technician needed a longer wrench", "the cover did not rattle", "the parts could not move")),
    ("The patient recovered", "slowly", "The patient had", "difficulty recovering", ("the doctor scheduled another visit", "her return to work was postponed", "she needed help with meals for weeks", "the family extended their stay")),
    ("The ladder shook", "badly", "The ladder shook with", "force", ("the painter climbed down", "the bucket nearly fell", "a passerby offered to hold it", "the foreman replaced it")),
)


def degree_pairs():
    family = "result_clause_degree_selection"
    adjective_rationale = "So directly marks the degree of a bare adjective or adverb."
    nominal_rationale = "Such marks degree in this plural or mass noun phrase."
    for ap_subject, adjective, np_subject, nominal, effects in RESULTS:
        for effect in effects:
            yield pair(family, "predicate_adjective", f"{ap_subject} {{target}} {adjective} that {effect}.", "so", "such", adjective_rationale)
            yield pair(family, "embedded_predicate_adjective", f"We heard {ap_subject[0].lower() + ap_subject[1:]} {{target}} {adjective} that {effect}.", "so", "such", adjective_rationale)
            yield pair(family, "object_nominal", f"{np_subject} {{target}} {nominal} that {effect}.", "such", "so", nominal_rationale)
            yield pair(family, "existential_nominal", f"There {'were' if ap_subject.endswith('were') else 'was'} {{target}} {nominal} that {effect}.", "such", "so", nominal_rationale)
    for clause, adverb, nominal_clause, nominal, effects in ADVERBIAL_RESULTS:
        for effect in effects:
            yield pair(family, "manner_adverb", f"{clause} {{target}} {adverb} that {effect}.", "so", "such", adjective_rationale)
            yield pair(family, "manner_nominal", f"{nominal_clause} {{target}} {nominal} that {effect}.", "such", "so", nominal_rationale)


TEMPORAL_EVENTS = (
    ("the stage crew moved the piano", "the piano move", ("the stage door stayed closed", "the ushers waited in the lobby", "the musicians tuned their instruments")),
    ("the committee discussed the budget", "the budget discussion", ("the visitors waited outside", "a clerk took notes", "the chair kept the door shut")),
    ("the choir rehearsed the anthem", "the choir rehearsal", ("the organist sat nearby", "the caretaker kept the hall quiet", "the teacher listened from the balcony")),
    ("the elevator was being repaired", "the repairs to the elevator", ("the tenants used the stairs", "the manager posted a notice", "deliveries went to the rear entrance")),
    ("the actors filmed the chase scene", "the filming of the chase scene", ("the police blocked traffic", "the director watched a monitor", "the neighbors watched from their windows")),
    ("the city held its spring parade", "the spring parade", ("vendors sold food in the square", "the buses took a different route", "the streets were crowded")),
    ("the miners changed shifts", "the shift change", ("the canteen stayed busy", "the supervisor checked the roster", "the crossing guard stood by the gate")),
    ("the referees reviewed the replay", "the replay review", ("the spectators fell silent", "the players gathered near the bench", "the coach spoke to the captain")),
    ("the firefighters inspected the building", "the fire inspection", ("the owners waited outdoors", "the caretaker followed them upstairs", "the front desk closed")),
    ("the film was being shown", "the film screening", ("the theater doors stayed closed", "the ushers stood in the aisle", "the projector rattled")),
    ("the electricians tested the generator", "the generator test", ("the staff went outside", "the gauges flickered", "the building fell quiet")),
    ("the students presented their projects", "the project presentations", ("the parents sat in the first row", "the teacher scored their work", "the visitors kept their phones silent")),
    ("the officials recounted the ballots", "the ballot recount", ("the observers watched closely", "the reporters waited outside", "a guard stayed near the door")),
    ("the captain gave a safety briefing", "the safety briefing", ("the passengers gathered on deck", "the crew checked the life jackets", "the music was switched off")),
    ("the painters repaired the murals", "the mural restoration", ("the gallery stayed closed", "the curator worked upstairs", "the visitors entered through a side door")),
    ("the windstorm swept through town", "the windstorm", ("people stayed indoors", "the trains stopped running", "the crews monitored the power lines")),
    ("the surgeons operated on the patient", "the operation", ("the patient's family waited nearby", "a nurse updated the chart", "the hallway remained quiet")),
    ("the orchestra recorded its final piece", "the recording of the final piece", ("the audience sat quietly", "the engineer watched the sound levels", "the stage lights remained on")),
    ("the bridge was closed for maintenance", "the bridge closure", ("the buses took a detour", "the crews repainted the railings", "commuters used the tunnel")),
    ("the gardeners trimmed the trees", "the tree trimming", ("the path was closed to visitors", "the lights near the branches were off", "the groundskeeper stood by the entrance")),
)


def temporal_pairs():
    family = "temporal_adjunct_complement_selection"
    for clause, nominal, observations in TEMPORAL_EVENTS:
        for observation in observations:
            for complement, good, bad, rationale in (
                (clause, "while", "during", "While introduces a finite temporal clause."),
                (nominal, "during", "while", "During takes a noun phrase denoting the event."),
            ):
                yield pair(family, "initial_adjunct", f"{{target}} {complement}, {observation}.", good.capitalize(), bad.capitalize(), rationale)
                initial = observation[0].upper() + observation[1:]
                yield pair(family, "final_adjunct", f"{initial} {{target}} {complement}.", good, bad, rationale)
                yield pair(family, "embedded_adjunct", f"We heard that {observation} {{target}} {complement}.", good, bad, rationale)


COMPLEMENT_EVENTS = (
    ("the drummer", "missed the cue", "miss the cue"),
    ("the landlord", "fixed the leak so quickly", "fix the leak so quickly"),
    ("the pilot", "spotted the other plane", "spot the other plane"),
    ("the driver", "came back before noon", "come back before noon"),
    ("the editor", "approved the headline", "approve the headline"),
    ("the chef", "forgot the recipe", "forget the recipe"),
    ("the dentist", "called after dinner", "call after dinner"),
    ("the volunteers", "stayed all night", "stay all night"),
    ("the owner", "offered a refund", "offer a refund"),
    ("the violinist", "left before the encore", "leave before the encore"),
    ("the electricians", "brought their own ladder", "bring their own ladder"),
    ("the courier", "found the key under the mat", "find the key under the mat"),
    ("the students", "finished in twenty minutes", "finish in twenty minutes"),
    ("the coach", "postponed practice", "postpone practice"),
)


def complementizer_pairs():
    family = "finite_infinitival_complementizer"
    for subject, finite, base in COMPLEMENT_EVENTS:
        for evaluation in ("surprising", "odd", "unusual", "unexpected", "remarkable"):
            for predicate, good, bad, rationale in (
                (finite, "that", "for", "That introduces a finite declarative clause."),
                (f"to {base}", "for", "that", "For introduces a to-infinitival clause with an overt subject."),
            ):
                complement = f"{{target}} {subject} {predicate}"
                yield pair(
                    family, "clausal_subject", f"{complement} was {evaluation}.",
                    good.capitalize(), bad.capitalize(), rationale,
                )
                yield pair(
                    family, "pseudocleft_predicate", f"What seemed {evaluation} was {complement}.",
                    good, bad, rationale,
                )
                yield pair(
                    family, "extraposed_object_in_relative_clause",
                    f"Anyone who found it {evaluation} {complement} could ask for an explanation.",
                    good, bad, rationale,
                )


POSSESSED_OBJECTS = (
    ("blue jacket", "jackets", "on the back of the chair"),
    ("green umbrella", "umbrellas", "next to the front door"),
    ("black backpack", "backpacks", "under the bench"),
    ("silver flashlight", "flashlights", "on the upper shelf"),
    ("brown suitcase", "suitcases", "beside the elevator"),
    ("striped scarf", "scarves", "on the coat rack"),
    ("red thermos", "thermoses", "by the window"),
    ("yellow raincoat", "raincoats", "on the hook"),
    ("plastic lunchbox", "lunchboxes", "in the cupboard"),
    ("blue calculator", "calculators", "on the desk"),
    ("gray bicycle helmet", "bicycle helmets", "under the stairs"),
    ("leather tool bag", "tool bags", "beside the workbench"),
    ("wooden clipboard", "clipboards", "on the counter"),
    ("folding chair", "folding chairs", "near the exit"),
    ("canvas apron", "aprons", "near the sink"),
)


def possessive_pairs():
    family = "possessive_determiner_pronoun"
    adnominal = "This possessive determiner introduces a noun phrase with an overt head."
    independent = "This independent possessive pronoun stands in for the whole noun phrase."
    for item, plural, location in POSSESSED_OBJECTS:
        for determiner, pronoun in (("my", "mine"), ("your", "yours"), ("our", "ours"), ("their", "theirs")):
            for template, context in (
                ("determiner_subject", f"This morning, {{target}} {item} was still {location}."),
                ("determiner_object", f"The clerk found {{target}} {item} {location}."),
                ("determiner_preposition_complement", f"Someone left a note next to {{target}} {item}."),
                ("determiner_question_subject", f"Is {{target}} {item} still {location}?"),
            ):
                yield pair(family, template, context, determiner, pronoun, adnominal)
            for template, context in (
                ("pronoun_predicative", f"I think the {item} {location} is {{target}}."),
                ("pronoun_in_except_phrase", f"The clerk checked every one of the {plural} except {{target}}."),
                ("pronoun_subject", f"Several {plural} were missing, and {{target}} was one of them."),
                ("pronoun_object", f"One of the {plural} was {location}, and the clerk also found {{target}}."),
            ):
                yield pair(family, template, context, pronoun, determiner, independent)


def pairs():
    yield from auxiliary_pairs()
    yield from degree_pairs()
    yield from temporal_pairs()
    yield from complementizer_pairs()
    yield from possessive_pairs()
