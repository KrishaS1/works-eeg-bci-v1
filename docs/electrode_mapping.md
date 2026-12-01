# Electrode mapping

The Cyton in this project is not wired as the OpenBCI Ultracortex default. BrainFlow's built-in names (`Fp1, Fp2, C3, C4, P7, P8, O1, O2`) are not used. The only copy of the map is `configs/channels.yaml`. Acquisition, epoching, training, the demo, and the foundation adapter all read it from there.

| Pin | Name |
|---|---|
| CH1 | C3 |
| CH2 | Cz |
| CH3 | C4 |
| CH4 | P3 |
| CH5 | Pz |
| CH6 | P4 |
| CH7 | O1 |
| CH8 | O2 |

A session stores this map in `session_metadata.json`. The named CSV columns follow the same order. Raw BrainFlow files keep BrainFlow's row layout; the names are applied from the EEG row list BrainFlow reports, not from `get_eeg_names`.

The reference and cap notes are optional text on the setup screen. They are stored with the participant so a next-day session can record that the cap was removed and put back on. They are not a person's name.

Expected sampling rate is 250 Hz. The file records the rate BrainFlow reports. Cue timing comes from the on-screen clock, not from that expected number.
