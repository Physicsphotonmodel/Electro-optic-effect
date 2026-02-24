import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig

np.set_printoptions(precision = 2)
plt.ion()
fig = plt.figure(figsize= (15,10))
ax = fig.add_subplot(111, projection='3d')
plt.show()


ax.plot([0, 0], [0, 0], [0, 10e-6], color='black', linestyle='--', alpha=0.5)
ax.view_init(elev=20, azim=45)

nx = 1.5
ny = 1.6
nz = 1.7

LiNbO3_r = np.zeros((6,3))

LiNbO3_r[0,1] = -3.4
LiNbO3_r[0,2] = 8.6
LiNbO3_r[1,1] = 3.4
LiNbO3_r[1,2] = 8.6
LiNbO3_r[2,2] = 30.8
LiNbO3_r[3,1] = 28
LiNbO3_r[4,0] = 28
LiNbO3_r[5,0] = -3.4

base_eps_r_initial = np.diag([1 / nx**2, 1 / ny**2, 1 / nz**2])
Elecfield_x = 0
Elecfield_y = 0
Elecfield_z = 0

theta = 0
phi = 0

I = np.eye(3)
k_hat = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)])
M = I - np.outer(k_hat,k_hat)

lambda0 = 1e-6
k0 = np.pi * 2 / lambda0
a = [0,0,0]
b = [0,0,0]

for i in range (1,1000):

    ax.clear()

    ray_pathx , ray_pathy, ray_pathz = [], [], []
    Elecfield_z = 1e8*i
    Elecfield_y = 1e8*i
    E_external = np.array([Elecfield_x,Elecfield_y, Elecfield_z])

    delta_eta = LiNbO3_r * 1e-12 @ E_external

    delta_eta_matrix = np.zeros((3,3))
    delta_eta_matrix[0,0] = delta_eta[0]
    delta_eta_matrix[0,1] = delta_eta[5]
    delta_eta_matrix[0,2] = delta_eta[4]
    delta_eta_matrix[1,0] = delta_eta[5]
    delta_eta_matrix[1,1] = delta_eta[1]
    delta_eta_matrix[1,2] = delta_eta[3]
    delta_eta_matrix[2,0] = delta_eta[4]
    delta_eta_matrix[2,1] = delta_eta[3]
    delta_eta_matrix[2,2] = delta_eta[2]
    

    inverse_eps_r_initial  = base_eps_r_initial + delta_eta_matrix
    new_eps_r = np.linalg.inv(inverse_eps_r_initial)

    eigenval, eigenvector = eig(new_eps_r, M)
    eigenval = np.real(eigenval)
    current_min = np.min(eigenval)
    
    finite_idx = np.where(np.isfinite(eigenval) & (eigenval > 0))[0]

    if len(finite_idx) >= 2:
        idx = finite_idx[np.argsort(eigenval[finite_idx])][-2:]
    else:
        continue

    n_eff = np.sqrt(eigenval[idx])
    
    E1, E2 = eigenvector[:, finite_idx[0]], eigenvector[:, finite_idx[1]]
    k1, k2 = k0* n_eff[0], k0* n_eff[1]
    length = np.linspace(0, 5e-6, 4000)

    if(np.dot(np.real(a),np.real(E1)) < 0):
        E1 = -E1
    
    if(np.dot(np.real(b),np.real(E2)) < 0):
        E2 = -E2

    a = E1
    b = E2
    
    for zi in length:

        E = E1*np.exp(1j* k1* zi) + E2*np.exp(1j* k2* zi)
        ray_pathx.append(np.real(E[0]))
        ray_pathy.append(np.real(E[1]))
        ray_pathz.append(zi)
    
    
    ax.plot(ray_pathx, ray_pathy, ray_pathz, label='Electric Field Path', color='blue', lw=1.5)
    ax.set_xlim(-2,2)
    ax.set_ylim(-2,2)
    ax.set_zlim(0, 5e-6)
    ax.set_xlabel('Ex (V/m)')
    ax.set_ylabel('Ey (V/m)')
    ax.set_zlabel('Propagation Distance z (m)')
    ax.set_title('3D Polarization Evolution in Biaxial Crystal')
    ax.legend(loc = 'upper right') 
    plt.pause(0.0001)



    
  
  
    
   










































