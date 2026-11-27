general problem
getting ultratrace -> beamforming EVERYTHING using DAS -> svd/clutter filtering to get the bubbles is quite expensive and inefficient
want to do this process in real time

ultrasound in a nutshell
emitter sends pulse, scatterer (in this case bubble, tissue, etc) sends echo back, emitter acts as reciever that picks up this echo + noise. find a way to find the moving bubbles from this data and then gps re-triangulation to find bubble (x,y,z) without beamforming or gpu

intial data 
looking at a single acq

![](pulse_6.PNG)

this is a single element across 6 pulses we see that its almost identicial, but when you overlay each pulse

![](pulse_overlaid.PNG)

theres small differences between the echo

this difference is comprised of three things

noise from the sensor
actual bubble movement through blood
slow movement of other factors

noise is characterized as being random, uncorrelated from one pulse from the next
bulk motion of tissue is slow, smooth, shared across depth
bubbles are localized

intial idea is to take the distribution of differences throughout the pulse and then try characterizing them
noise shouldnt be related from one pulse to the next

coherence between pulses
problem: tissue drift can also be coherent across pulses. could measure differences/distriobution of differences to find coherent, but need to define coherence directly.

what is a bubble (claude)
How it moves

It's carried passively, so it goes wherever the surrounding blood goes at the same speed. It can't leave the vessel.
Its path is the vessel's path: smooth and continuous, with gentle curves, in any 3D orientation.
Speed depends on the vessel. Capillaries are around 1 mm/s or slower, and larger vessels are tens of mm/s. The published images from this work span 0 to 38 mm/s.
At 222 frames a second, it moves between roughly 0.005 and 0.17 mm per frame, always a fraction of a wavelength. From one frame to the next it barely moves, but over many frames it travels a long way.
In arteries the speed pulses with the heartbeat. Within a vessel, flow is faster in the centre than near the walls.

How long it's there

It stays in view until it flows out of the imaged volume: a fraction of a second for a fast one, the whole acquisition for a slow one.
Bubbles don't appear or vanish mid-vessel. One enters from an edge and leaves from an edge, unless it's destroyed, which is rare at imaging pressures.

"single strong point source of spherical echoes, sliding smoothly along a fixed curve by a small fraction of a wavelength per frame"

so look for something with smooth movement on a fixed path across pulses

What you need to reason it out

The bubble's echo reaches an element after the sound has travelled from the probe to the bubble and from the bubble to that element. When the bubble moves a little, that total path length changes a little, and everything follows from that change. Two questions to work through with your numbers:

Does the echo land in a different sample? Compare how far a bubble moves per frame (at most about 0.17 mm) with what one sample represents (0.256 mm of depth).
Does the echo's phase change? Compare the change in path length with the wavelength (0.8 mm). One full wavelength of path change is one full turn of phase.
