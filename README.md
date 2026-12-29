# Rumsakustik

A desktop app that draws your home cinema or listening room in 3D and calculates how sound behaves in it. *Rumsakustik* is Swedish for "room acoustics".

![Sound spreading from the front left speaker as a cloud of dots](docs/images/waves.jpg)

*The room, speakers and names in the pictures are made-up examples.*

## What it does

| Tab | |
|---|---|
| **Bass** | Bass response at every seat from all active speakers and subwoofers, with level, delay and polarity. Measured curves can be laid on top. |
| **Modes** | All room modes, which ones your sources excite and what they look like in 3D. |
| **Map** | Sound level across the whole room at any bass frequency, so you can see where the nulls are. |
| **Waves** | Press **Play** to watch a sound travel through the room and bounce, as a cloud of dots or as slices. |
| **Reflections** | Every early reflection: which surface it hits, how late it arrives and how strong it is. |
| **Impulse** | Impulse response over the whole frequency range, bass decay over time, ISO 3382 measures, and *listening*: hear a sound file as it would sound in the room. |
| **Reverb** | Reverberation time per octave band from the materials (Sabine and Eyring), next to the measured one. |
| **Measured** | Your own measurements from REW and Anthem ARC Genesis. |

Rooms can have leaning walls, knee walls and sloping ceilings. Every surface has a material, and you can add absorbers, curtains and windows.

![Pressure map at 52 Hz](docs/images/map.jpg)
![Reflections](docs/images/reflections.jpg)
![Impulse response](docs/images/impulse.jpg)

## Install

You need Python 3.11 or later.

```sh
git clone https://github.com/Parmstig/rumsakustik.git
cd rumsakustik
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m rumsakustik
```

On Windows, use `.venv\Scripts\pip` and `.venv\Scripts\python` instead. On Linux you also need PortAudio to listen from the app (package `portaudio` or `libportaudio2`); saving as WAV works without it.

It has been developed and tested on Linux with Python 3.14. Windows and macOS are untested. The first simulation takes a little longer because the code is compiled.

## Measurements from REW and ARC

Choose **File → Import measurements** (Ctrl+I) or drop the files on the window.

| File | From | Contents |
|---|---|---|
| `.mdat` | REW | All measurements in the file with frequency response, phase and impulse response. REW does not have to be installed. |
| `.txt`, `.frd`, `.csv` | REW *Export → Measurement as text* and other programs | Frequency, dB and optional phase |
| `.arc3` | ARC Genesis (*Save*) | One curve per profile, speaker and microphone position, plus ARC's delay and level. The average over the positions is preselected. |
| `.zip` | | Any of the above |

A measurement with an impulse response (REW `.mdat`) also gives measured reverberation time, the bass decay and the ISO 3382 measures, and you can listen through it. ARC and text files only contain the frequency response.

## How it calculates

- **Modes and bass response:** exact for a box, otherwise the Helmholtz equation on a grid (finite differences).
- **Waves:** the wave equation in time (FDTD) with absorbing walls, compiled with [Numba](https://numba.pydata.org). The absorption of each wall is matched to the table value for sound from all directions.
- **Impulse response:** wave simulation in the bass; image sources and ray tracing with [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) above.
- **ISO 3382 measures:** [pyrato](https://github.com/pyfar/pyrato) and [pyfar](https://github.com/pyfar/pyfar).
- **Reflections:** exact image sources, also with slopes.

The tests check the methods against known answers and against each other: free-field level and arrival time, the modes of a box, diffuse-field level, Eyring's formula, and pyroomacoustics for reflections in a room with a slope.

```sh
.venv/bin/python -m pytest tests
```

### Limits

- The result is no better than the absorption values. They are typical table values, so measure when it matters.
- Speakers are treated as points that radiate equally in all directions. Their own frequency response and the crossover filters are not included.
- The modal model uses rigid walls, with damping from the reverberation time. It applies below the Schroeder frequency.
- Sloping surfaces become small steps in the grids.
- Furniture is not modelled, and a treatment is spread evenly over its surface.
- Listening is in mono, without the direction of the sound.

## Your equipment list (optional)

The **Equipment** tab reads a Markdown file and lets you place the items in the room:

```markdown
## My system
### Speaker: Model name
- 2 pcs, bookshelf
### Subwoofer: Model name
- 13 inch, sealed
```

Choose the file in the tab, or set the environment variable `RUMSAKUSTIK_EQUIPMENT`.

## Coordinates

Metres, with the origin in the front left corner on the floor. **x** runs from the front wall (the screen) into the room, **y** from left to right and **z** up. A slope starts on the wall at the *start height* and meets the ceiling *inset* metres in.

## Files

Projects are saved in `~/.local/share/rumsakustik/rumsakustik.db` (SQLite). The app sends nothing over the network.

## License

[MIT](LICENSE). The fonts IBM Plex and Barlow are under the SIL Open Font License.

Not affiliated with REW, Anthem or any other company mentioned here.
