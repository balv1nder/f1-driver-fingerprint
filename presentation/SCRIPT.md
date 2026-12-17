# Video presentation: script and format

**Title:** Whose Lap Is It? Identifying Formula 1 Drivers from Car Telemetry, and Why the Car Gets in the Way
**Length:** about 11–12 minutes (no limit was set; this is long enough to cover methods, results and ablations,
short enough to keep attention).
**Format:** slides with the speaker's camera in a corner + two short live demos of the Streamlit app.
**Speakers:** **A = Balvinder** (story, data, methods), **B = Supraja** (results, demo, analysis). Swap freely;
the point is that both of you speak for roughly half the time.

Every number below is taken from the report or recomputed from `runs/`. Don't round them differently on the
slides.

---

## 0. How to produce it

**Slides.** The finished 19-slide deck, with this script in each slide's speaker notes, is at
https://claude.ai/artifact/D4U3ArPetw4a9aBGDNwFJr (downloads as PowerPoint or PDF). Its own figures are in
`presentation/figures/`. If you rebuild or extend it yourselves, the figures you need are in the repo, and every chart
in the app has a camera icon (top-right on hover) that downloads a clean PNG:

| Slide | Figure | Where |
|---|---|---|
| 6 | model comparison bars | app → Results tab (camera icon), or Table 1 of the report |
| 8 | channel ablation bars | app → Results tab |
| 8 | saliency overview | `runs/cnn_weekend_speed-throttle-brake-n_gear-rpm_s0/figures/saliency_overview.png` |
| 8 | saliency on Monaco | `runs/cnn_weekend_speed-throttle-brake-n_gear-rpm_s0/figures/saliency_track_Monte Carlo.png` |
| 6 / 9 | confusion matrix | `runs/cnn_weekend_speed-throttle-brake-n_gear-rpm_s0/figures/confusion_matrix.png` or app |
| 9 | transfer stacked bars | app → "Driver or car?" tab |

**Demo.** Start it before recording:

```bash
source .venv/bin/activate
streamlit run app.py            # opens http://localhost:8501
```

Open it once before recording so the data and models are loaded (the first load takes about 10 s). In Chrome,
zoom to about 110–125% so text is readable in the video, hide the bookmarks bar and close other tabs.

**Recording.** Easiest options:
- *Together, remote:* a Zoom/Teams/Meet call, one of you shares the screen, and you record the meeting. Both
  faces appear automatically.
- *Mac, one person at a time:* QuickTime → File → New Screen Recording (or `Cmd+Shift+5`), with Photo Booth or the
  Zoom self-view as the camera bubble.
- *Most control:* OBS Studio (free): one scene with slides + webcam, one with the browser.

Record **each section separately** (especially the demos), then join them in iMovie, CapCut or DaVinci Resolve.
Retakes become cheap and the timing stays tight. Export 1080p MP4.

**Rehearse the demo clicks** below once before recording. The app runs live, so a different lap gives
different numbers. The defaults (2025 Monaco/LEC lap 5, and Hamilton at 2025 Qatar) are the ones the script
describes.

---

## 1. Title (0:00 – 0:20) · A

**Slide:** title, both names, CentraleSupélec, Deep Learning course project 2026. Background: a track map or the
telemetry plot from the app.

> Hi, I'm Balvinder, and with Supraja we worked on this question: can a neural network tell which Formula 1 driver
> drove a lap, using only the car's telemetry? And, as it turns out, what is it really recognising when it does?

## 2. The hook (0:20 – 1:00) · A

**Slide:** two overlaid telemetry traces (LEC vs HAM at Monaco, screenshot from the app's first tab), with the
question "Same corner, same car class... who is who?"

> F1 commentators love to talk about driving style: one driver brakes later, another gets on the throttle
> earlier. Since 2023, the telemetry of every car, in every session, has been public. So we can actually test
> that claim. Here are two laps of Monaco: speed, throttle, brake, gear and RPM. They look almost identical.
> Our question is: from **one lap** like this, can a model say **who was driving**?

## 3. Why this is hard (1:00 – 1:45) · A

**Slide:** three bullets: *all drivers are at the limit* · *a lap also depends on car, track, tyres, fuel,
traffic* · *teammates share the same car*.

> This is a multichannel time-series classification problem with about 29 classes. It's harder than it sounds.
> Everyone drives at the limit of the car, so the differences between drivers are small. And a lap depends on a
> lot of things that have nothing to do with the driver: the car, the track, the tyres, the fuel load, traffic.
> That means a network could reach high accuracy through **shortcuts**, for example recognising the *car*
> instead of the *person*. Keep that in mind; it's the second half of our story. Our starting point was work on
> fingerprinting drivers of ordinary road cars from CAN-bus data, by Enev and colleagues. We move that idea to
> professional drivers and deep sequence models.

## 4. Data (1:45 – 3:00) · A

**Slide:** pipeline diagram: *OpenF1 API → download → clean laps → resample by distance → 5 × 300 tensor*.
Key numbers in big type: **93,480 laps · 31 drivers · 93 race weekends · 26 circuits · 2023–2026**.

> All our data comes from the free OpenF1 API. We wrote a downloader that collected every race and every sprint
> from 2023 to 2026, with car telemetry for every driver: speed, throttle, brake, gear, engine RPM.
>
> We first measured what the data really looks like. Telemetry arrives at about **4 hertz**, that is one sample
> every 14 metres or so of track, and the brake is only on or off. So this is coarse data, not the kilohertz
> data the teams have.
>
> Then we cleaned it. We drop lap one, pit laps, wet-tyre laps, and anything slower than 107% of the median lap,
> which removes safety-car laps, heavy traffic and big mistakes.

**Slide:** "How a lap becomes a tensor": show the app's 4th tab or a screenshot of one lap.

> The key pre-processing step: we integrate speed to get the distance travelled, and resample every channel on
> **300 points equally spaced in distance**. So every lap becomes a 5 × 300 tensor that is aligned by **position on
> track**, not by time. Point 150 is always the same place on the circuit, whoever is driving. As a sanity check,
> the cut laps have the real circuit length, for example 5.3 km at Bahrain.

## 5. Splits and methods (3:00 – 4:30) · A

**Slide:** splits, as three small boxes:
*weekend: 20% of race weekends held out* · *track: whole circuits held out (Imola, Las Vegas, Monza)* ·
*transfer: drivers' laps after changing team held out*.

> One thing we were careful about: consecutive laps of the same driver in the same race are almost identical. If
> we split randomly by lap, the test set would be full of near-copies of training laps and accuracy would be
> massively inflated. So we hold out **entire race weekends**: the model has never seen any lap from a test race.
> We also have a harder split where entire **circuits** are held out, and a third one, the transfer split, which
> we'll come back to.

**Slide:** four model boxes with parameter counts.
- Random forest on 77 hand-crafted features (baseline, like Enev et al.)
- 1D ResNet: 3 residual blocks, kernels 7/5/3, global average pooling (428k params)
- BiLSTM: stride-2 conv + 2-layer bidirectional LSTM (611k)
- Transformer: 30 patches of 10 points, 3 encoder layers (157k)

Footer: *AdamW, one-cycle LR, label smoothing 0.1, 15 epochs, shift and scale augmentation.*

> We compare four models. The baseline is a random forest on hand-crafted statistics per channel, as in the
> road-car paper. Then three deep sequence models: a 1D residual CNN, a bidirectional LSTM, and a small
> Transformer that treats the lap as 30 patches, like a 1D vision transformer. All are trained the same way, with
> AdamW, a one-cycle schedule and light augmentation, about 20 minutes each on a laptop GPU.

*(Hand over:)* > Supraja will now show you what came out.

## 6. Main results (4:30 – 5:30) · B

**Slide:** model comparison bar chart. Big callouts: **chance 3.4% → random forest 36% → CNN 91.3%**.

> Thanks. With 29 drivers, chance is 3.4%. The hand-crafted random forest already reaches 36%, ten times chance,
> so a driver signal clearly exists. But deep models are far better. The CNN reaches **91.3%** on race weekends it
> has never seen, averaged over three seeds, each holding out different weekends. The LSTM gets 80%, and the
> Transformer, which we didn't tune, only 59%; convolutions suit these local patterns like braking zones and
> corner exits.
>
> Two more numbers. On **circuits never seen in training** the CNN still gets **88.5%**, so it's not memorising
> track layouts. And if we let it vote over all the laps of one driver in one race, it gets the driver right
> **98%** of the time.

## 7. Live demo 1: guess the driver (5:30 – 7:00) · B

**Screen:** app, tab **Guess the driver** (default: 2025 Monaco, LEC, lap 5).

> Let me show you this live. This is a lap from Monaco 2025, a race the model never saw in training. On the left
> are the five telemetry channels along the lap. *(Point.)* On the right is the track, coloured by **saliency**,
> meaning which parts of the lap most influenced the model's answer.
>
> And the model says... **Leclerc**, with 69% confidence, which is correct. Over all 70 of his laps in this race,
> every single one was attributed to Leclerc.

**Click:** the overlay dropdown is already on HAM. Point at the RPM panel.

> Here I've overlaid Hamilton's lap from the same race, in a different car. The speed profiles are nearly the
> same, but look at RPM and gear: the shapes differ. Remember this, because it will matter.

**Click:** radio → **Mystery lap**, then **New mystery lap**.

> Let's try a random one. Before revealing it: the model's top guess is *(read it)*. *(Click **Reveal the
> driver**.)* And it was *(read)*.

*(If it's wrong, that's fine, and actually better:)* > Notice that when it's wrong, the second guess, in orange,
is very often the teammate, the other driver of the same car.

## 8. What does the model look at? Ablations and saliency (7:00 – 8:15) · B

**Slide:** channel ablation bar chart. Callout: **RPM alone: 72.5%**.

> So which signals matter? We retrained the same CNN on subsets of channels. With all five: 93%. Remove RPM and
> gear: 69%. But **RPM on its own** gives **72.5%**, more than speed, throttle and brake together.
>
> That's suspicious. Engine RPM mostly reflects the power unit, the gear ratios and the setup of the car, not
> what the driver does with their feet. Throttle and brake alone, the channels closest to the driver's own
> actions, still give 60%, which is 17 times chance, so a real driving-style signal is there too.

**Slide:** saliency overview + Monaco track saliency.

> The saliency maps agree. With all channels, RPM gets 43% of the attribution, speed 25%, throttle 16%, gear 15%,
> and the on/off brake only 2%. Along the lap, the model focuses on corner exits and acceleration zones, and the
> pattern differs between drivers.

**Slide:** confusion matrix with the teammate boxes highlighted.

> And look at the confusion matrix. The orange boxes group teammates. Most mistakes fall inside a box: **44%**
> of all errors name the teammate driving the same car. So our question becomes: **is the model recognising the
> driver, or the car?**

## 9. Driver or car? The team-transfer test (8:15 – 10:00) · B, demo inside

**Slide:** the idea, in one line: *Nine drivers changed team between 2023 and 2026. Hold out every lap they drove
for the new team. The model only knows them from their old car.*

> To separate the two, we use a natural experiment: drivers who changed teams. Nine drivers have at least 300
> race laps with two different teams, for example Hamilton from Mercedes to Ferrari, Sainz from Ferrari to
> Williams. We remove from training every lap they drove for their new team, about 15,000 laps, and then ask
> the model who is driving the new car.

**Screen:** app, tab **Driver or car?**.

> On normal held-out races this model still gets 93%. On the transferred drivers in their new car it drops to
> **15.3%**. Each bar is one driver. Blue is "recognised as himself", orange is "predicted as a driver the model
> had seen in that team's car". For Hamilton at Ferrari, about 80% of his laps are attributed to drivers the
> model knew from the Ferrari: Leclerc, Sainz or Bearman. Only 6% are recognised as Hamilton. Hadjar's Red Bull
> laps go mostly to Verstappen, 73%.

**Point:** on the right, Hamilton, 2025 Qatar. Read the bars and the caption. Then scroll to the HAM-vs-LEC overlay.

> Here's one of Hamilton's Ferrari laps in Qatar. The model names a Ferrari driver, not Hamilton. And this
> overlay shows why: Hamilton and Leclerc in the same race, same car, and the gear and RPM traces lie almost on
> top of each other. The car shapes those signals.
>
> It's not all car, though. Hülkenberg (43%) and Ocon (35%) are still recognised as themselves in a new car.

**Click:** model radio → **without RPM and gear**.

> If we remove RPM and gear, the pull towards the new car weakens. Pérez, for example, is recognised 24% of the
> time instead of 5%. But overall new-car accuracy stays low, 12%, because even speed depends on the car.

## 10. Discussion and limitations (10:00 – 11:00) · A

**Slide:** two columns: *What works* / *Caveats*.

> So our results support two statements at once. One: public telemetry identifies the driver of a lap with over
> 90% accuracy, even on unseen circuits, and almost perfectly over a whole race; deep sequence models do this far
> better than hand-crafted features. Two: most of that fingerprint belongs to the **combination of driver and
> car**. The model is accurate partly for the wrong reason, a textbook case of shortcut learning, and only the
> controlled transfer test revealed it.
>
> Some limitations. The data is coarse: 4 hertz and a binary brake, so details like the exact braking point are
> blurred. The transfer test mixes up team and season, since most moves happened together with new cars and, in
> 2026, new regulations, and it covers only nine drivers. And we didn't tune the Transformer.

## 11. Conclusion and next steps (11:00 – 11:40) · A (or both)

**Slide:** three takeaways + "Next: adversarial training against the team label / per-car normalisation".

> To wrap up: we built a pipeline and a dataset of 93,000 laps from public data; a 1D CNN identifies the driver
> from a single lap with 91% accuracy; and ablations, saliency and the transfer test show that it mostly
> recognises **who drives which car**. The natural next step is to remove the car signal explicitly, for example
> with adversarial training against the team label, to look for a truly car-independent fingerprint.
>
> Thanks for watching. The code, the report and the demo are all in our repository.

---

## Backup answers (if you record a Q&A or want extra lines)

- **Why distance resampling, not time?** Laps have different durations; by distance, index *i* is the same
  place on track for everyone, so the CNN compares like with like.
- **Why not a random lap split?** Consecutive laps are near-duplicates; it leaks. Our `within` debug split shows
  this effect, and it's not used in the report.
- **Why the Transformer is weak:** untuned, little data per class, and patching at 10 points blurs the local
  shapes (braking/acceleration) that the CNN's small kernels pick up.
- **Why is "a driver of the new team's car" not only the current teammate?** The model may have seen several
  drivers in that team's car in training, from different seasons (for Ferrari: Leclerc, Sainz, and Bearman, who
  stood in for one race in 2024).
