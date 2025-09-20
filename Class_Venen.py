import numpy as np
import RungeKutta
import matplotlib.pyplot as plt

class ODE:
    def __init__(self, rho = 1, k_R = 1, A_0 = 1, K = 1,m = 1, n = 1, P_0 = 0,
                 P = 0,P_ext = 0,P_d = 0, C_0 = 1,start = 0, end = 1,V = 1,
                 V_d = 1,V_0 = 1,V_0_d = 1, Q = 1,Q_d = 1,vtyp = None,
                 Q_in = None, Q_out = None, P_in = None, P_out = None, is_arterie = False ):
        
        self.start = start                                          # Start der Berechnung
        self.end = end                                              # Ende der Berechnung
        self.rho = rho                                              #
        self.k_R = k_R                                              #
        self.A_0 = A_0                                              # Referenz 
        self.K = K                                                  #
        self.m = m                                                  #
        self.n = n                                                  #
        self.P_0_function = P_0                                     # Referenz Druck
        "Für das Debugin hilfreich manchmal eine Funktion zu sein"
        if callable(self.P_0_function):
           self.P_0 = self.P_0_function(self.start)
        else:
           self.P_0 = self.P_0_function
        self.P = P                                                  # Druck
        self.P_ext = P_ext                                          # Druck von außen
        "Für das Debugin hilfreich manchmal eine Funktion zu sein"
        self.P_d_function = P_d                                     # Druck in der zweiten Hälfte des Gefäß (nötig für QiQo)
        if callable(self.P_d_function):
           self.P_d = self.P_d_function(self.start)
        else:
           self.P_d = self.P_d_function
        if is_arterie:
           self.C_0 = 2 * self.ell * self.A_0 / self.K
        else:
           self.C_0 = C_0
        self.ell = self.end - self.start                            # Länge des Gefäß
        self.V = V                                                  # Volumen
        self.V_0 = V_0                                              # Volumen zum Start
        self.V_0_d = V_0_d                                          # Volumen zum Start zweiter Teil
        self.V_d = V_d
        self.Q = Q                                                  # Flussrate
        self.Q_d = Q_d
        self.vtyp = vtyp                                            #Welche Art von Gefäß es ist (Also QP,PQ,PP,QQ)
        self.Q_in_function = Q_in                                   #Flussrate am Eingang
        if callable(self.Q_in_function):
           self.Q_in = self.Q_in_function(self.start)
        else:
           self.Q_in = self.Q_in_function
        self.P_in_function = P_in
        if callable(self.P_in_function):
         self.P_in = self.P_in_function(self.start)
        else:
           self.P_in = self.P_in_function
        self.Q_out_function = Q_out
        if callable(self.Q_out_function):
         self.Q_out = self.Q_out_function(self.start)
        else:
           self.Q_out = self.Q_out_function
        self.P_out_function = P_out
        if callable(self.P_out_function):
         self.P_out = self.P_out_function(self.start)
        else:
           self.P_out = self.P_out_function
           
    
    @property
    def A_hat(self):
        return self.V / self.ell 
    
    @property
    def A_d_hat(self):
        return self.V_d / self.ell 
    
    @property
    def R(self):
        return self.rho * self.k_R * self.ell / self.A_hat**2

    @property
    def L(self):
        return self.rho * self.ell / self.A_hat

    
    def system(self):
        raise NotImplementedError("This method should be implemented by subclasses")
    
    def get_presure_in(self):
       raise NotImplementedError("This method should be implemented by subclasses")
    
    def get_presure_out(self):
       raise NotImplementedError("This method should be implemented by subclasses")
       
    
class PiQo(ODE): # Gefäßtyp an der Druck (Eingang) und Flussrate (Ausagang) bekannt sind 
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vtyp = "PQ"       

    def system(self): #Baut das DGL auf 
      #self.P = self.P_ext + self.P_0 + self.K * ((self.A_hat / self.A_0)**self.m - (self.A_hat / self.A_0)**self.n)
      self.P = (self.V - self.V_0) / self.C_0 + self.P_ext #Linerarer Druck fürs Debugen
      dV = self.Q - self.Q_out
      dQ = 1 / self.L * (self.P_in -self.R * self.Q - self.P)  
      return np.array([dV, dQ])
    
    def get_pressure_out(self):                 #Bestimmung des Drucks am Ausgang
        P_out = self.P - self.R / 2 * self.Q_out
        return P_out
    
    def get_presure_in(self):
       raise ValueError("Pressure is known in this case")

class QiPo(ODE): # Gefäßtyp an der Flussrat (Eingang) und Druck (Ausagang) bekannt sind 
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vtyp = "QP"

    def system(self):
      self.P = self.P_ext + self.P_0 + self.K * ((self.A_hat / self.A_0)**self.m - (self.A_hat / self.A_0)**self.n)
      # self.P = (self.V - self.V_0) / self.C_0 + self.P_ext #Linerarer Druck fürs Debugen
      dV = self.Q_in - self.Q
      dQ = 1 / self.L * (self.P - self.R * self.Q - self.P_out)  
      return np.array([dV, dQ])
    
    def get_pressure_in(self):      #Berechnung des Drucks am Eingang
        P_in = self.P + self.R / 2 * self.Q_in

    def get_presure_out(self):
       raise ValueError("Pressure is known in this case")


class PiPo(ODE): # Gefäßtyp an der Druck (Eingang) und Druck (Ausagang) bekannt sind 
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vtyp = "PP"   

    def system(self):
      self.P = self.P_ext + self.P_0 + self.K * ((self.A_hat / self.A_0)**self.m - (self.A_hat / self.A_0)**self.n)
      # self.P = (self.V - self.V_0) / self.C_0 #Linerarer Druck fürs Debugen
      dV = self.Q - self.Q_d
      dQ = 2 / self.L * (self.P_in -self.R/2 * self.Q - self.P)
      dQ_d = 2 / self.L * (self.P -self.R / 2 * self.Q_d - self.P_out)  
      return np.array([dV, dQ, dQ_d])
    
    def get_presure_out(self):
       raise ValueError("Pressure is known in this case")
    
    def get_presure_in(self):
       raise ValueError("Pressure is known in this case")
    

class QiQo(ODE): # Gefäßtyp an der Flussrat (Eingang) und Flussrate (Ausgang) bekannt sind 
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vtyp = "QQ"   

    def system(self):
      self.P = self.P_ext + self.P_0 + self.K * ((self.A_hat / self.A_0)**self.m - (self.A_hat / self.A_0)**self.n)
      self.P_d = self.P_ext + self.P_0 + self.K * ((self.A_d_hat / self.A_0)**self.m - (self.A_d_hat / self.A_0)**self.n)
      # self.P = (self.V - self.V_0) / self.C_0  #Linerarer Druck fürs Debugen
      # self.P_d = (self.V_d - self.V_0_d) / self.C_0  #Linerarer Druck fürs Debugen
      dV = self.Q_in - self.Q
      dQ = 1 / self.L * (self.P - self.R * self.Q - self.P_d)
      dV_d = self.Q - self.Q_out  
      return np.array([dV, dQ, dV_d])
    
    def get_Pressure_in(self):            #Berechnung des Drucks am Eingang
       P_in = self.P + self.R/2 * self.Q_in
       return P_in
    
    def get_Pressure_out(self):           #Berechnung des Drucks am Ausgang
       P_out = self.P_d - self.R / 2 * self.Q_out
       return P_out


"Die folgende Klasse kann verschiedene Gefäßtypen koppeln und baut dabei das DGL auf. Hier kann man es"
"dann auch lösen lassen. Desweiteren werden alle Schritte aktualisiert, was für den Löser wichtig ist."



class Junction:
    def __init__(self):
      self.equations = [] #Speichert die Differentialgleichungen und damit neuen Werte
      self.junctions = np.zeros((0,0)) #Speichert welche Vene, mit welcher gekoppelt ist ()
      self.couplings = [[0]]  #Speichert das selbe wie junctions nur Speichereffizienrter
      self.n = 0           #Speichert die Anzahl der Gefäße
      self.vene_typ = [] #Speichert den Typ der Gefäße
      self.venes = [] #Speichert die kompletten Gefäße
    

    def add_vene(self, ode_instance: ODE, in_junction = None):

      "Hier können Gefäße der Gleichung hinzugefügt werden."
      if not isinstance(ode_instance, ODE):
            raise TypeError("Object musst inherit from ODE!")
      
      "Die Abfrage sorgt dafür dass kein Gefäß einfach frei herumliegt oder das erste Gefäß ist, obwohl es es nicht ist."
      if (self.n > 0 and (0 in in_junction)) or in_junction == None:
         raise ValueError("Please add [0] if it's the first vessel, or add the junctions!")
      
      "Prüft, das sich das Gefäß nicht an noch nicht exisiterende Gefäße koppelt. Man kann nr an schon existierende Gefäße koppeln."
      for i in in_junction:
         if i >= self.n+1:
            raise ValueError("Can only connect to existing vessels!")
      
      "Die nächsten Fälle prüfen, ob alle nötigen Funktionen eingefügt eingefügt worden."
      if ode_instance.vtyp == "QP":
        if ode_instance.Q_in == None or ode_instance.P_out == None:
          raise ValueError("Enter all neccesary functions")
        result = ode_instance.system
        self.equations.append(result)

      if ode_instance.vtyp == "PQ":
        if ode_instance.P_in == None or ode_instance.Q_out == None:
          raise ValueError("Enter all neccesary functions")
        result = ode_instance.system
        self.equations.append(result)

      if ode_instance.vtyp == "PP":
        if ode_instance.P_in == None or ode_instance.P_out == None:
            raise ValueError("Enter all neccesary functions")
        result = ode_instance.system
        self.equations.append(result)

      if ode_instance.vtyp == "QQ":
        if ode_instance.Q_in == None or ode_instance.Q_out == None:
            raise ValueError("Enter all neccesary functions")
        result = ode_instance.system
        self.equations.append(result)
      

      "Hier wird nun die Martix aktuallisiert."
      self.n = self.n + 1
      new_matrix = np.zeros((self.n,self.n))
      if self.junctions.size > 0:
         new_matrix[:self.n-1,:self.n-1] = self.junctions
      self.junctions = new_matrix

      "Hier wird die das Array aktuallisiert, das die Verbindungspunkte speichert"
      if self.n > 1:
        self.couplings.append(in_junction)
        for i in in_junction:
           if i == 0:
              continue
           self.junctions[i-1][self.n-1] =+ 1

      "Die Gefäße werden noch gespeichert und deren Typen auch."
      self.vene_typ.append(ode_instance.vtyp)
      self.venes.append(ode_instance)


    "Zeigt die Matrix mit den Verbindungen"
    def show_junctions(self):
       print(self.junctions)
    
    "Zeigt alle Typen der Gefäße"
    def show_vene_typ(self):
       print(self.vene_typ)
    
    "Gibt die Matrix zurück"
    def get_junctions(self): #returns the Matrix
       return self.junctions
    
    "Gibt die Typen zurück"
    def get_vene_typ(self): #returns the array with the typs
       return self.vene_typ
    
    "Zeigt die kompakterer Form der Verbindungen"
    def show_coupling(self):
       print(self.couplings)

    "Gibt die Verbindungen zurück"
    def get_coupling(self):
       return self.couplings
    
    def add_coupling(self,parent_number, daughters_numbers):
       for i in daughters_numbers:
         self.junctions[parent_number -1, i-1] = 1
         self.couplings[i-1].append(parent_number)

    "Hier wird nun das Koppeln von 2 Gefäßen eingebaut."         
    def __Two_junction_step__(self, parent, daughter):
      "Erhalte die Typen der beiden Gefäßen. Dabei ist Parent das zu erst kommende Gefäß"
      ptyp = parent.vtyp
      dtyp = daughter.vtyp

      "Nicht alle Verbindungen sind erlaubt. Hier werden die falschen abgefangen."
      if ptyp == "QQ" and (dtyp == "QP" or dtyp == "QQ") \
      or ptyp == "QP" and (dtyp == "PQ" or dtyp == "PP") \
      or ptyp == "PQ" and (dtyp == "QQ" or dtyp == "QP") \
      or ptyp == "PP" and (dtyp == "PP" or dtyp == "PQ"):
         raise ValueError("These types are not compatible!")

      "Hier kommen nun die Kopplungsregeln."
      if ptyp == "QQ":
         "Um das Debugen einfacher zu machen, werden die Typen aufgeteilt, obwohl immer das gleiche passiert."
         if dtyp == "PQ":
               parent.Q_out = daughter.Q
               daughter.P_in = parent.P - parent.R / 2 * daughter.Q
         if dtyp == "PP":
               parent.Q_out = daughter.Q
               daughter.P_in = parent.P - parent.R / 2 * daughter.Q

      if ptyp == "QP":
         if dtyp == "QP":
               daughter.Q_in = parent.Q
               daughter.P = parent.P_out
         if dtyp == "QQ":
               daughter.Q_in = parent.Q
               daughter.P = parent.P_out

      if ptyp == "PP":
         if dtyp == "QP":
               daughter.Q_in = parent.Q_d
               daughter.P = parent.P_out
         if dtyp == "QQ":
               daughter.Q_in = parent.Q_d
               daughter.P = parent.P_out

      if ptyp == "PQ":
         if dtyp == "PP":
               parent.Q_out = daughter.Q
               daughter.P_in = parent.P - parent.R / 2 * daughter.Q
         if dtyp == "PQ":
               parent.Q_out = daughter.Q
               daughter.P_in = parent.P - parent.R / 2 * daughter.Q


    "Hier wird nun die 3-er Verknüpfung der Gefäße eingebaut"
    def __Three_junction_step__(self,parent, daughter1, daughter2):
       
       "Wieder werden die Typen gesammelt."
       ptyp = parent.vtyp
       d1typ = daughter1.vtyp
       d2typ = daughter2.vtyp
       
       "Hier kommen nun die Kopplungsregeln."
       if ptyp == "QQ":
          if d1typ == "PP" and d2typ == "PP":
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
          elif (d1typ == "PP" and d2typ == "PQ") or (d1typ == "PQ" and d2typ == "PP"):
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
          
          elif d1typ == "PQ" and d2typ == "PQ":
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
          else:
             raise ValueError("These types are not compatible!")
          
       if ptyp == "PQ":
          if d1typ == "PP" and d2typ == "PP":
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
          elif (d1typ == "PP" and d2typ == "PQ") or (d1typ == "PQ" and d2typ == "PP"):
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
          
          elif d1typ == "PQ" and d2typ == "PQ":
             parent.Q_out = daughter1.Q + daughter2.Q
             daughter1.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
             daughter2.P_in = parent.P - parent.R / 2 * (daughter1.Q + daughter2.Q)
             #parent.P_d - parent.R / 2 * (daughter1.Q + daughter2.Q)
          else:
             raise ValueError("These types are not compatible!")
             
    

    "Hier wird nun immer der neue Schritt gemacht. Dabei werden die letzten beiden Funktionen immer aufgerufen"
    def __set_new_step__(self, time,new_values):
       
       where_in_equations = 0 #Speichert die Variablen, damit die richtigen neu gesetzt werden

       "Jetzt werden erstmal alle Variablen auf deren bestimmten Werte gesetzt"
       for i in range(self.n):
         
         "Speichert das Gefäß und sein Typ"
         check_typ = self.vene_typ[i]
         first_vene = self.venes[i]

         "Je nach dem welchen Typen wir haben, müssen wir 3 Variablen setzten."
         if check_typ == "QQ":

            "Setzt die neuen Werte ein"
            first_vene.V = new_values[where_in_equations]
            first_vene.Q = new_values[where_in_equations + 1]
            first_vene.V_d = new_values[where_in_equations + 2]
            "Aktuallisiert die Funktionswerte"
            if callable(first_vene.Q_in_function):
               first_vene.Q_in = first_vene.Q_in_function(time)

            if callable(first_vene.Q_out_function):
               first_vene.Q_out = first_vene.Q_out_function(time)
            "Wird für das Debugen teilweise Verwendet"
            if callable(first_vene.P_d_function):
               first_vene.P_d = first_vene.P_d_function(time)
            where_in_equations = where_in_equations + 3 #setze für nächstes Gefäß

         elif check_typ == "PP":

            "Setzt die neuen Werte ein"
            first_vene.V = new_values[where_in_equations]
            first_vene.Q = new_values[where_in_equations + 1]
            first_vene.Q_d = new_values[where_in_equations + 2]

            "Setzt die neuen Werte ein"
            if callable(first_vene.P_in_function):
               first_vene.P_in = first_vene.P_in_function(time)

            if callable(first_vene.P_out_function):
               first_vene.P_out = first_vene.P_out_function(time)
            "Wird für das Debugen verwendet"
            if callable(first_vene.P_0_function):
               first_vene.P_0 = first_vene.P_0_function(time)

            where_in_equations = where_in_equations + 3 #für den nächsten Schritt
         else:

            "Setzt die neuen Werte ein"
            first_vene.V = new_values[where_in_equations]
            first_vene.Q = new_values[where_in_equations + 1]


            "Setzt die neuen Werte ein"
            if callable(first_vene.Q_in_function):
               first_vene.Q_in = first_vene.Q_in_function(time)

            if callable(first_vene.Q_out_function):
               first_vene.Q_out = first_vene.Q_out_function(time)

            if callable(first_vene.P_in_function):
               first_vene.P_in = first_vene.P_in_function(time)

            if callable(first_vene.P_out_function):
               first_vene.P_out = first_vene.P_out_function(time)
            "wird für das Debugen teilweise verwendet"
            if callable(first_vene.P_0_function):
               first_vene.P_0 = first_vene.P_0_function(time)

            where_in_equations = where_in_equations + 2 #für den nächsten Schritt

       for i in range(1,self.n): #Guckt in welchen Kopplungen das Gefäß i steht
          number_of_couplings = sum(self.junctions[i-1,:]) #Bestimmt, wie viele Gefäße miteinander verbunden sind
          if number_of_couplings == 1: #Kopplung von zwei gefäßen
             parent = self.venes[self.couplings[i][0] - 1] #setzt das erste Gefäß
             daughter = self.venes[i] #setzt das zweite Gefäß
             self.__Two_junction_step__(parent, daughter) #aktualisiert



          elif number_of_couplings == 2: #Kopplung von drei Gefäßen
             parent = self.venes[self.couplings[i][0] - 1]
             daughter1 = self.venes[self.couplings[i][0]]
             daughter2 = self.venes[self.couplings[i][0] + 1]
             self.__Three_junction_step__(parent,daughter1,daughter2)



    "Für den Löser die Rückgabefunktion"
    def return_function(self,t,y):
       self.__set_new_step__(t,y) #Setzt die neuen Werte
       return_values = [] #Speicherort für die Werte der Differentialgleichungen
       for i in self.equations:
          return_values.append(i()) #Hier werden die Werte des jeweiligen Differentialgleichungssystem bestimmt
       return np.concatenate([r.ravel() for r in return_values]) #Damit die Werte selbst nur ein 1D-Array sind und keine Matrix
    

    "Noch in arbeit ein eigener Löser. Nicht sicher, ob er beendet wird."
    def solve_system(self, start_values, RK_attributs, method_type = "Ex", timestep = 0.1, integration_length = [0,1],
                      integration_type = None, Volume = True, Flow_rate = True, tol =1e-10, legend = False):
       if len(RK_attributs) != 4:
          raise ValueError("Please enter only Matrix A and vector b,c. Also in this order")
       if len(integration_length) != 2 or (integration_length[1] <= integration_length[0]):
          raise ValueError("Please enter valid integration area! Example [0,1]")
       A, b, c, b_tilde = RK_attributs

       if method_type == "Ex":
          if integration_type != "adaptiv" or integration_type != "Adaptiv": 
            solver = RungeKutta.Ex_fest(self.return_function, 0, start_values, 
                                       0.1, A, b, c)
          else:
             solver = RungeKutta.Ex_adap(self.return_function, 0, start_values, 
                                       0.1, A, b, c, b_tilde= b_tilde, tol = tol)
       else:
          if integration_type != "adaptiv" or integration_type != "Adaptiv": 
             solver = RungeKutta.Imp_fest(self.return_function, 0, start_values, 
                                       0.1, A, b, c)
          else:
             solver = RungeKutta.Imp_adap(self.return_function, 0, start_values, 
                                       0.1, A, b, c, b_tilde= b_tilde, tol = tol)
       solver.solve()
       y = solver.y
       t = solver.t
       plt.plot(t,y[0][0])
       for i in range(1,len(self.venes)):
          return


        
       
             
          



       
       
       


    
if __name__ == "__main__":
   "Tests"
   








