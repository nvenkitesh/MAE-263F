Solar Array Deployment Final Project README:





How to Run:



pip install numpy matplotlib



python main.py







File structure:

model.py: builds planar rod geometry, Voronoi nodal masses, BCs, and initial/target states 

der\_energy.py: computes stretching, bending (κ = 2tan(Φ/2))

simulation.py: inner deployment loop, advancing nodal positions/velocities (q, v) and tracking energies, lock-out metrics, and bus loads 

optimization.py: outer EI optimization loop

main.py: end-to-end driver 



The .m MATLAB file draws the FBD

