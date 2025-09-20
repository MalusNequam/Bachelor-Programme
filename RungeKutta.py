
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
"Für Verfahren mit Länge 1, bitte ein Array eingeben."
class ODE_Solver:
    def __init__(self, f, t0, tend, y0, dt, A, b, c, b_tilde = None, tol = 1e-1):
        self.f = f
        self.t0 = t0
        self.tend = tend
        self.y0 = np.atleast_1d(y0)
        self.dt = dt
        self.t = np.arange(t0, tend, dt)
        self.y = np.zeros((int((tend - t0)/dt), len(self.y0)))
        self.y[0] = y0
        self.A = A
        self.b = b
        self.c = c
        self.b_tilde = b_tilde # Für Schrittweitensteuerung
        self.tol = tol
        self.all_errors = None
        self.max_error = 0

    def solve(self):
        raise NotImplementedError("This method should be implemented by subclasses")

    def plot(self, analytical_solution = None, name = None):
        plt.figure(figsize=(10, 6))
        if name is None:
            for i in range(self.y.shape[1]):
                plt.plot(self.t, self.y[:, i], label=f'Numerical Solution y{i+1}')
            if analytical_solution is not None:
                y_analytical = np.array([analytical_solution(t) for t in self.t])
                for i in range(y_analytical.shape[1]):
                    plt.plot(self.t, y_analytical[:, i],".")
        else:
            for i in range(self.y.shape[1]):
                plt.plot(self.t, self.y[:, i], label=name[i])
            if analytical_solution is not None:
                y_analytical = np.array([analytical_solution(t) for t in self.t])
                for i in range(y_analytical.shape[1]):
                    plt.plot(self.t, y_analytical[:, i], '--')
        plt.xlabel('Time t')
        plt.ylabel('Solution y')
        plt.legend()
        plt.show()
    
    def calculate_error(self, exakt, maximum=False, ordnung=1):

        exact_values = np.array([exakt(ti) for ti in self.t])
        er = abs(exact_values - self.y)
        er = np.array([np.linalg.norm(row, ord=ordnung) for row in er])

        if maximum:
            return er.max()
        else:
            return er

            
        
    
    def calculate_convergence_rate(self, exact_solution=None, type = None, plot = False):
        if abs(self.tend - self.t0) < 1 / 5:
            raise ValueError("Brauche mindestens Intervallänge von 0.2!")
        if type != "Ex" and type != "Imp":
            raise ValueError("Bitte entweder Imp oder Ex angeben!")    
        hs = [1/2, 1/4, 1/8, 1/16, 1/32]
        errors = []
        if type == "Ex":
            for h in hs:
                solver = Ex_fest(self.f, self.t0, self.tend, self.y0, h, self.A, self.b, self.c)
                solver.solve()
            
                exact_values = np.array([exact_solution(ti) for ti in solver.t])
                numerical_values = np.array(solver.y)
            
                error = np.max(np.linalg.norm(numerical_values - exact_values, axis=1))
                errors.append(error)
        
        
        else:
            for h in hs:
                solver = Imp_fest(self.f, self.t0, self.tend, self.y0, h, self.A, self.b, self.c)
                solver.solve()
            
                exact_values = np.array([exact_solution(ti) for ti in solver.t])
                numerical_values = np.array(solver.y)
            
                error = np.max(np.linalg.norm(numerical_values - exact_values, axis=1))
                errors.append(error)


        rates = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors)-1)]
        if plot:
            plt.figure(figsize=(10, 6))
            plt.loglog(np.array([1/5, 1/10, 1/20, 1/40]),rates, '--', label="Test")
            plt.show()
        print(rates)
        print("Konvergenzrate:", rates[-1])
        return rates[-1]
        
        
class Ex_adap(ODE_Solver):
       
    def solve(self, p=None, alpha=1.2, beta=0.7, gamma=0.8, count=False,show_steps = False):
        self.y = [np.array(self.y0)]
        self.t = [self.t0]
        sdim = len(self.y0)
        s = len(self.b)
        h = self.dt
        step = self.t0
        eps = 1e-10 
        if show_steps:
            steps = [0]
        if count:
            accepted = 0
            rejected = 0

        if p is None:
            raise ValueError("Bitte Ordnung des schwächeren Verfahrens angeben!")
        counter = 0
        while step < self.tend:
            # if h > 0.4:
            #     h = 0.2
            y_current = self.y[-1]

            # Stufenberechnung
            niu = np.zeros((s, sdim))
            for i in range(s):
                sum_term = np.sum([self.A[i, l] * niu[l] for l in range(i)], axis=0) if i > 0 else 0
                niu[i] = self.f(step + self.c[i] * h, y_current + h * sum_term)

            y5 = y_current + h * sum(self.b_tilde[i] * niu[i] for i in range(s))
            y4 = y_current + h * sum(self.b[i] * niu[i] for i in range(s))

            
            err = np.linalg.norm(y5 - y4) / (np.linalg.norm(y5) + eps)

            h_opt = h * (self.tol / (err * gamma+ 1e-10)) ** (1 / (p + 1))
            h_opt = min(alpha * h, max(beta * h, h_opt))
            if err < self.tol or counter == 1000:

                if count:
                    accepted += 1
                
                step += h
                self.t.append(step)
                
                self.y.append(y5.copy())
                h = min(h_opt, self.tend - step)
                if h >= (self.tend - step) + 10**-4:
                    h = max(h,self.dt)
                if show_steps:
                    steps.append(h)
                counter = 0
            else:
                counter += 1
                if count:
                    rejected += 1
                h = h_opt
        if count:
            print(f"✅ Akzeptierte Schritte: {accepted}")
            print(f"❌ Verworfene Schritte: {rejected}")
        self.y = np.array(self.y)
        self.t = np.array(self.t)

        if show_steps:
            steps = np.array(steps)
            plt.figure(figsize=(10, 6))
            plt.plot(self.t, steps, label="Schrittweiten")
            plt.grid(True)
            plt.xlabel('Time t')
            plt.ylabel('Stepsize')
            plt.show()


            

class Ex_fest(ODE_Solver):
    def solve(self):
        dim = len(self.y0)
        self.t = np.arange(self.t0, self.tend + self.dt, self.dt)
        self.y = np.zeros((len(self.t), dim))
        self.y[0] = self.y0

        s = len(self.b)
        is_euler = np.isscalar(self.A) or (isinstance(self.A, np.ndarray) and self.A.ndim == 1)

        for j in range(1, len(self.t)):
            t_j = self.t[j-1]
            y_j = self.y[j-1]
            K = np.zeros((s, dim))

            for i in range(s):
                ti = t_j + self.c[i] * self.dt
                if is_euler:
                    yi = y_j
                else:
                    yi = y_j + self.dt * np.dot(self.A[i, :i], K[:i])
                K[i] = self.f(ti, yi)

            sum_term = np.dot(self.b, K)
            self.y[j] = y_j + self.dt * sum_term

class Imp_fest(ODE_Solver):
    def solve(self):
        sdim = len(self.y0)
        s = len(self.b)  # Anzahl der Stufen
        self.t = np.arange(self.t0, self.tend + self.dt, self.dt)
        self.y = np.zeros((len(self.t), sdim))
        self.y[0] = self.y0
        for j in range(1, len(self.t)):
            t_j = self.t[j-1]
            y_j = self.y[j-1]

            
            K = np.ones((s, sdim)) * self.f(t_j, y_j)

            def eq(K_flat):
                K = K_flat.reshape((s, sdim))
                residuals = []
                for i in range(s):
                    ti = t_j + self.c[i] * self.dt
                    yi = y_j + self.dt * np.dot(self.A[i], K)
                    res = K[i] - self.f(ti, yi)
                    residuals.append(res)
                return np.array(residuals).flatten()

            K_flat = fsolve(eq, K.flatten())
            K = K_flat.reshape((s, sdim))
            print
            self.y[j] = y_j + self.dt * np.dot(self.b, K)


class Imp_adap(ODE_Solver):
    def solve(self,p = None, alpha = 1.2,beta = 0.7, gamma = 0.8, count=False, show_steps = False):
        self.y = [np.array(self.y0)]
        self.t = [self.t0]
        sdim = len(self.y0)
        s = len(self.b)
        h = self.dt
        eps = 1e-10
        step = self.t0
        if p == None:
            raise ValueError("Bitte Ordnung des schwächeren Verfahren angeben!")

        if show_steps:
            steps = [0]

        if count:
            accepted = 0
            rejected = 0
        while step < self.tend:

            step = step + h

            # Initialisiere K mit f(t_j, y_j)
            t_current = self.t[-1]
            y_current = self.y[-1]
            K = np.ones((s, sdim)) * self.f(t_current, y_current)

            def eq(K_flat):
                K = K_flat.reshape((s, sdim))
                residuals = []
                for i in range(s):
                    ti = t_current + self.c[i] * h
                    yi = y_current + h * np.dot(self.A[i], K)
                    res = K[i] - self.f(ti, yi)
                    residuals.append(res)
                return np.array(residuals).flatten()

            K_flat = fsolve(eq, K.flatten())
            K = K_flat.reshape((s, sdim))

            y5 = y_current + h * sum(self.b_tilde[i] * K[i] for i in range(s))
            y4 = y_current + h * sum(self.b[i] * K[i] for i in range(s))

            err = np.linalg.norm(y5 - y4) / (np.linalg.norm(y5) + eps)
                
            h_opt = h * (self.tol / err * gamma)**(1/(p+1))
            h_opt = min(alpha * h,max(beta * h,h_opt) )

            if err < self.tol:
        
                    h = min(h_opt,self.tend-step)
                    self.t.append(step)
                    self.y.append(y5.copy())
                    if count:
                        accepted += 1

                    if show_steps:
                        steps.append(h)

                    
            else:
                if count:
                    rejected += 1
                step = step - h
                h = h_opt

        self.y = np.array(self.y)
        self.t = np.array(self.t) 
        if count:
            print(f"✅ Akzeptierte Schritte: {accepted}")
            print(f"❌ Verworfene Schritte: {rejected}")

        if show_steps:
            steps = np.array(steps)
            plt.figure(figsize=(10, 6))
            plt.plot(self.t, steps, label="Schrittweiten")
            plt.grid(True)
            plt.xlabel('Time t')
            plt.ylabel('Stepsize')
            plt.show()




if __name__ == "__main__":
    #Test explizite Verfahren
    # b = np.array([1/6,1/3,1/3,1/6])
    # c = np.array([0,1/2,1/2,1])
    # A = np.array([[0,0,0,0],[1/2,0,0,0],[0,1/2,0,0],[0,0,1,0]])
    
    #Test explizite Verfahren (adaptiv)
    # c = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
    # A = np.array([
    #     [0,0,0,0,0,0,0],
    #     [1/5,0,0,0,0,0,0],
    #     [3/40, 9/40,0,0,0,0,0],
    #     [44/45, -56/15, 32/9,0,0,0,0],
    #     [19372/6561, -25360/2187, 64448/6561, -212/729,0,0,0],
    #     [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656,0,0],
    #     [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84,0]
    # ], dtype=object)
    # b5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])  # 5. Ordnung
    # b4 = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])  # 4. Ordnung
    
    # Test implizite Verfahren
    A_mid = np.array([[0.5]])
    b_mid = np.array([1.0])
    c_mid = np.array([0.5])

    #Test implizite Verfahren (adptiv)
    # γ = 0.4358665215
    # c_esdirk = np.array([0, γ, 1.0])
    # A_esdirk = np.array([
    #     [0.0,     0.0,           0.0],
    #     [γ,       γ,             0.0],
    #     [0.71793326075, 0.28206673925, γ]
    #     ])
    # b_esdirk = np.array([0.71793326075, 0.28206673925, γ])
    # b_esdirk_hat = np.array([0.4358665215, 0.5641334785, 0.0])
    

    delta_t = 1/10

    def exakt(t):
        return np.array([np.sin(t),np.cos(t)])
    def f(t,y):
        return np.array([y[1],-y[0]])
    
    h = Imp_fest(f, 0, 20, [0,1], delta_t, A_mid, b_mid, c_mid ,tol = 1e-3)
    h.solve()
    h.plot(exakt)
    h.calculate_convergence_rate(exact_solution= exakt,type = "Imp")
