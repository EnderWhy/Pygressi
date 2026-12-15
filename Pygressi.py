import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

# --- AFFICHAGE IMMÉDIAT DU SPLASH SCREEN ---
root_temp = tk.Tk()
root_temp.withdraw()  # Cache la fenêtre principale pendant le chargement

splash = tk.Toplevel(root_temp)
splash.overrideredirect(True)
splash.configure(bg="#FFFFFF")

largeur_sp, hauteur_sp = 340, 140
pos_x = (splash.winfo_screenwidth() - largeur_sp) // 2
pos_y = (splash.winfo_screenheight() - hauteur_sp) // 2
splash.geometry(f"{largeur_sp}x{hauteur_sp}+{pos_x}+{pos_y}")

cadre = tk.Frame(splash, bg="white", highlightbackground="#1E5AA8", highlightthickness=2)
cadre.pack(fill=tk.BOTH, expand=True)

canvas_logo = tk.Canvas(cadre, width=64, height=64, bg="white", highlightthickness=0)
canvas_logo.pack(side=tk.LEFT, padx=(20, 10), pady=20)
canvas_logo.create_line(10, 8, 10, 54, 58, 54, width=2, fill="black")
canvas_logo.create_line(10, 54, 24, 12, width=2, fill="#008000")
canvas_logo.create_line(10, 54, 16, 36, 26, 23, 40, 17, 56, 15, smooth=True, width=2.5, fill="#E50000")
for cx, cy in [(15, 38), (24, 24), (36, 19), (49, 16)]:
    canvas_logo.create_line(cx - 3, cy, cx + 3, cy, width=1.5, fill="#0000CC")
    canvas_logo.create_line(cx, cy - 3, cx, cy + 3, width=1.5, fill="#0000CC")

zone_texte = tk.Frame(cadre, bg="white")
zone_texte.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 15), pady=25)
tk.Label(zone_texte, text="Pygressi", font=("Segoe UI", 16, "bold"), fg="#1E5AA8", bg="white").pack(anchor="w")
tk.Label(zone_texte, text="Ouverture de Pygressi en cours...", font=("Segoe UI", 10), fg="#444444", bg="white").pack(anchor="w", pady=(6, 0))

splash.update()

# --- CHARGEMENT DES BIBLIOTHÈQUES LOURDES ---
import re
import os
import io
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.fft import rfft, rfftfreq
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# --- VERSION DE L'APPLICATION ---
# VERSION = "[lettre grecque] [numéro de version].[numéro de sous-version].[numéro de build]"
VERSION = "alpha 0.0.1"

# =====================================================================
# 1. MOTEUR DE DONNÉES & PARSEUR / SÉRIALISEUR .RW3
# =====================================================================
class PageExperience:
    """Représente une page d'expérience Pygressi."""
    def __init__(self, nom="Page 1"):
        self.nom = nom
        self.commentaires = []
        self.parametres = {}
        self.df = pd.DataFrame()
        self.unites = {}
        self.expressions_texte = ""

def parser_fichier_rw3(filepath):
    """Parseur universel pour fichiers Pygressi (.rw3) toutes versions."""
    with open(filepath, "r", encoding="latin-1", errors="replace") as f:
        lignes = [l.rstrip("\r\n") for l in f]

    page = PageExperience(nom=os.path.splitext(os.path.basename(filepath))[0])
    entetes, unites, donnees = [], [], []
    bloc_donnees_trouve = False

    def decouper_ligne(l):
        if "\t" in l:
            return [c.strip() for c in l.split("\t")]
        elif ";" in l:
            return [c.strip() for c in l.split(";")]
        else:
            return [c.strip() for c in re.split(r"\s{2,}", l.strip())]

    def est_nombre(val):
        if val in ["", "?", "NaN", "nan", "-"]:
            return True
        return bool(re.match(r"^[+-]?(\d+([.,]\d*)?|\.\d+)([eE][+-]?\d+)?$", val))

    for i, ligne in enumerate(lignes):
        l_strip = ligne.strip()
        if not l_strip:
            continue

        if l_strip.startswith("'"):
            page.commentaires.append(l_strip)
            continue

        colonnes = decouper_ligne(ligne)
        colonnes_non_vides = [c for c in colonnes if c != ""]

        nb_numeriques = sum(1 for c in colonnes_non_vides if c not in ["?", "NaN", "nan", "-"] and est_nombre(c))

        if len(colonnes_non_vides) >= 2 and nb_numeriques >= 2 and all(est_nombre(c) for c in colonnes_non_vides):
            if not bloc_donnees_trouve:
                bloc_donnees_trouve = True
                for k in range(1, min(4, i + 1)):
                    cand = decouper_ligne(lignes[i - k])
                    cand_clean = [c for c in cand if c != ""]
                    if len(cand_clean) >= len(colonnes_non_vides) and not lignes[i - k].strip().startswith("'"):
                        if not entetes:
                            entetes = cand_clean
                        else:
                            unites = entetes
                            entetes = cand_clean
                            break

            valeurs = []
            for c in colonnes_non_vides:
                if c in ["?", "NaN", "nan", "-"]:
                    valeurs.append(np.nan)
                else:
                    valeurs.append(float(c.replace(",", ".")))
            donnees.append(valeurs)

        elif bloc_donnees_trouve:
            if len(donnees) > 2:
                break

    if not donnees:
        raise ValueError("Aucune donnée numérique détectée dans ce fichier .rw3.")

    nb_cols = max(len(r) for r in donnees)
    donnees_propres = [r + [np.nan] * (nb_cols - len(r)) for r in donnees]

    noms_cols = []
    for idx in range(nb_cols):
        nom = entetes[idx] if idx < len(entetes) and entetes[idx] else f"G{idx+1}"
        nom = re.sub(r"[^\wλµΩαβγθ]", "_", nom)
        unite = unites[idx] if idx < len(unites) else ""
        noms_cols.append(nom)
        page.unites[nom] = unite

    page.df = pd.DataFrame(donnees_propres, columns=noms_cols)
    if len(page.commentaires) > 1:
        page.nom = page.commentaires[1].lstrip("'")[:25]
    page.expressions_texte = "\n".join(page.commentaires) + ("\n" if page.commentaires else "")
    return page

def ecrire_fichier_rw3(filepath, page):
    """Sérialise un objet PageExperience au format natif Pygressi (.rw3)."""
    lignes = ["REG3", f"'{page.nom}"]

    for ligne in page.expressions_texte.splitlines():
        l = ligne.strip()
        if l and l != f"'{page.nom}":
            lignes.append(l)

    if not page.df.empty:
        cols = list(page.df.columns)
        unites = [page.unites.get(c, "") for c in cols]

        lignes.append("\t".join(cols))
        lignes.append("\t".join(unites))

        for _, row in page.df.iterrows():
            valeurs_str = [f"{v:.10g}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("?" if pd.isna(v) else str(v)) for v in row]
            lignes.append("\t".join(valeurs_str))

    with open(filepath, "w", encoding="latin-1", errors="replace", newline="\r\n") as f:
        f.write("\n".join(lignes) + "\n")

# =====================================================================
# PYGRESSI
# =====================================================================
class PygressiApp(tk.Toplevel):
    def _definir_icone_personnalisee(self):
        fig_ico, ax_ico = plt.subplots(figsize=(1.28, 1.28), dpi=100)
        fig_ico.patch.set_facecolor("white")
        ax_ico.set_facecolor("white")

        x = np.linspace(0, 5, 100)
        y = 1 - np.exp(-x)

        # Tangente verte + courbe rouge + croix bleues
        ax_ico.plot([0, 1.15], [0, 1.15], color="#008000", lw=2.2)
        ax_ico.plot(x, y, color="#E50000", lw=2.5)
        xp = np.array([0.4, 0.9, 1.5, 2.2, 3.0, 3.8, 4.6])
        yp = 1 - np.exp(-xp) + np.array([-0.04, 0.05, -0.03, 0.04, -0.05, 0.03, -0.02])
        ax_ico.plot(xp, yp, "+", color="#0000CC", markersize=7, markeredgewidth=1.8)

        # Inscription "Pygressi" en bas à droite
        ax_ico.text(4.85, 0.08, "Pygressi", color="#0000FF", fontsize=11,
                    fontweight="bold", ha="right", va="bottom", family="sans-serif")

        ax_ico.set_xlim(0, 5)
        ax_ico.set_ylim(0, 1.2)
        ax_ico.spines["top"].set_visible(False)
        ax_ico.spines["right"].set_visible(False)
        ax_ico.spines["left"].set_linewidth(1.8)
        ax_ico.spines["bottom"].set_linewidth(1.8)
        ax_ico.set_xticks([])
        ax_ico.set_yticks([])
        fig_ico.subplots_adjust(left=0.08, right=0.96, top=0.95, bottom=0.08)

        buf = io.BytesIO()
        fig_ico.savefig(buf, format="png", dpi=100)
        plt.close(fig_ico)
        buf.seek(0)

        self._icone_app = tk.PhotoImage(master=self, data=buf.read())
        self.iconphoto(True, self._icone_app)

    def __init__(self):
        super().__init__(root_temp)
        import tkinter.font as tkfont
        tkfont.nametofont("TkMenuFont").configure(family="Segoe UI", size=13)
        self.option_add("*Menu.font", ("Segoe UI", 13))
        self.title(f"Pygressi - {VERSION} - [Sans titre]")
        self._definir_icone_personnalisee()
        self.state("zoomed")
        self.configure(bg="#F0F0F0")
        self.protocol("WM_DELETE_WINDOW", self.quitter_application)

        self.style = ttk.Style(self)
        if "vista" in self.style.theme_names():
            self.style.theme_use("vista")
        elif "clam" in self.style.theme_names():
            self.style.theme_use("clam")
        self.style.configure("Treeview", font=("Segoe UI", 11), rowheight=28)
        self.style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))

        self.page_courante = PageExperience("Page 1")
        self.mode_angle = "Degré"
        self.vue_active = "Grandeurs"
        self.sous_vue_grandeurs = "Expressions"

        self.var_x = tk.StringVar()
        self.var_y = tk.StringVar()
        self.var_modele = tk.StringVar(value="Linéaire : a * x + b")
        self.var_expr_modele = tk.StringVar(value="a * x + b")

        self._construire_menus()
        self._construire_barre_modes()
        self._construire_barre_pages()
        self._construire_conteneur_principal()
        self._afficher_vue("Grandeurs")

    def quitter_application(self):
        plt.close("all")
        root_temp.quit()
        root_temp.destroy()

    # -----------------------------------------------------------------
    # BARRE DE MENUS SUPÉRIEURE
    # -----------------------------------------------------------------
    def _construire_menus(self):
        menubar = tk.Frame(self, bg="#F0F0F0", bd=1, relief=tk.FLAT)
        menubar.pack(side=tk.TOP, fill=tk.X)

        self.popup_actif = None
        self.btn_menu_actif = None

        def fermer_popup(event=None):
            if self.popup_actif:
                self.popup_actif.destroy()
                self.popup_actif = None
            if self.btn_menu_actif:
                self.btn_menu_actif.configure(bg="#F0F0F0")
                self.btn_menu_actif = None

        # Ferme le menu uniquement si on clique en dehors d'un élément de menu
        self.bind("<Button-1>", lambda e: fermer_popup() if not getattr(e.widget, "_est_menu", False) else None)
        # Ferme aussi le menu si on appuie sur Échap
        self.bind("<Escape>", fermer_popup)

        def ouvrir_popup(btn_parent, items):
            if self.btn_menu_actif == btn_parent and self.popup_actif:
                fermer_popup()
                return

            fermer_popup()
            self.btn_menu_actif = btn_parent
            btn_parent.configure(bg="#CCE4F7")

            popup = tk.Toplevel(self)
            popup.overrideredirect(True)
            popup.configure(bg="#A0A0A0", bd=1)
            self.popup_actif = popup

            x = btn_parent.winfo_rootx()
            y = btn_parent.winfo_rooty() + btn_parent.winfo_height()
            popup.geometry(f"+{x}+{y}")

            conteneur = tk.Frame(popup, bg="white", padx=2, pady=2)
            conteneur.pack(fill=tk.BOTH, expand=True)

            for item in items:
                if item == "---":
                    ttk.Separator(conteneur, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=3)
                else:
                    label, cmd, accel = item

                    def executer(c=cmd):
                        fermer_popup()
                        self.after(10, c)

                    b = tk.Button(
                        conteneur, text=f"  {label:<30} {accel}  ", font=("Segoe UI", 12),
                        bg="white", fg="black", activebackground="#0078D7", activeforeground="white",
                        anchor="w", relief=tk.FLAT, pady=4, command=executer
                    )
                    b._est_menu = True
                    b.bind("<Enter>", lambda e, w=b: w.configure(bg="#0078D7", fg="white"))
                    b.bind("<Leave>", lambda e, w=b: w.configure(bg="white", fg="black"))
                    b.pack(fill=tk.X)

        def ajouter_entree_barre(titre, items):
            btn = tk.Button(
                menubar, text=titre, font=("Segoe UI", 12), bg="#F0F0F0", fg="black",
                activebackground="#CCE4F7", relief=tk.FLAT, padx=10, pady=4
            )
            btn._est_menu = True
            btn.configure(command=lambda b=btn, it=items: ouvrir_popup(b, it))

            def survol_titre(event, b=btn, it=items):
                if self.popup_actif is not None:
                    if self.btn_menu_actif != b:
                        ouvrir_popup(b, it)
                else:
                    b.configure(bg="#E5F1FB")

            def quitter_titre(event, b=btn):
                if self.btn_menu_actif != b:
                    b.configure(bg="#F0F0F0")

            btn.bind("<Enter>", survol_titre)
            btn.bind("<Leave>", quitter_titre)
            btn.pack(side=tk.LEFT)

        ajouter_entree_barre("Fichier", [
            ("Nouveau", self.nouveau_fichier, "Ctrl+N"),
            ("Ouvrir (.rw3, .csv, .txt)...", self.ouvrir_fichier, "Ctrl+O"),
            ("Enregistrer sous (.rw3, .csv)...", self.enregistrer_sous, "Ctrl+S"),
            "---",
            ("Quitter", self.quitter_application, "")
        ])

        ajouter_entree_barre("Edition", [
            ("Copier les résultats", self.copier_presse_papier, "")
        ])

        ajouter_entree_barre("Fenêtre", [
            ("Grandeurs", lambda: self._afficher_vue("Grandeurs"), ""),
            ("Graphe", lambda: self._afficher_vue("Graphe"), ""),
            ("Fourier", lambda: self._afficher_vue("Fourier"), ""),
            ("Statistique", lambda: self._afficher_vue("Statistique"), "")
        ])

        ajouter_entree_barre("Pages", [
            ("Renommer la page...", self.renommer_page, "")
        ])

        ajouter_entree_barre("Options", [
            ("Basculer Degré / Radian", self.basculer_angle, "")
        ])

        ajouter_entree_barre("Aide", [
            ("À propos de Pygressi", lambda: messagebox.showinfo(
                "À propos", f"Portage non officiel Python de Regressi\nVersion : {VERSION}\nMoteur scientifique : NumPy / SciPy / Matplotlib"), "")
        ])

        self.bind("<Control-o>", lambda e: self.ouvrir_fichier())
        self.bind("<Control-n>", lambda e: self.nouveau_fichier())
        self.bind("<Control-s>", lambda e: self.enregistrer_sous())

    # -----------------------------------------------------------------
    # BARRE DE NAVIGATION PRINCIPAL
    # -----------------------------------------------------------------
    def _construire_barre_modes(self):
        barre = tk.Frame(self, bg="#E1E1E1", bd=1, relief=tk.RAISED)
        barre.pack(side=tk.TOP, fill=tk.X)

        font_icones = ("Segoe UI", 14)
        tk.Button(barre, text="📄", font=font_icones, bg="#E1E1E1", relief=tk.FLAT, padx=6, pady=4, command=self.nouveau_fichier).pack(side=tk.LEFT, padx=3, pady=3)
        tk.Button(barre, text="📂", font=font_icones, bg="#E1E1E1", relief=tk.FLAT, padx=6, pady=4, command=self.ouvrir_fichier).pack(side=tk.LEFT, padx=3, pady=3)
        tk.Button(barre, text="💾", font=font_icones, bg="#E1E1E1", relief=tk.FLAT, padx=6, pady=4, command=self.enregistrer_sous).pack(side=tk.LEFT, padx=3, pady=3)

        ttk.Separator(barre, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=4)

        self.btns_modes = {}
        modes = [
            ("Grandeurs", "▦ Grandeurs", "#1E5AA8"),
            ("Graphe", "📈 Graphe", "#A81E5A"),
            ("Fourier", "📊 Fourier", "#2E7D32"),
            ("Statistique", "📐 Statistique", "#8E24AA"),
        ]
        for nom, texte, couleur in modes:
            btn = tk.Button(
                barre, text=texte, font=("Segoe UI", 13, "bold"), fg=couleur,
                bg="#E1E1E1", activebackground="#CCE4F7", relief=tk.FLAT, padx=14, pady=6,
                command=lambda n=nom: self._afficher_vue(n)
            )
            btn.pack(side=tk.LEFT, padx=4, pady=3)
            self.btns_modes[nom] = btn

    # -----------------------------------------------------------------
    # BARRE D'ONGLET DE PAGE
    # -----------------------------------------------------------------
    def _construire_barre_pages(self):
        barre_page = tk.Frame(self, bg="#F5F5F5", bd=1, relief=tk.SUNKEN)
        barre_page.pack(side=tk.TOP, fill=tk.X)
        self.lbl_page = tk.Label(
            barre_page, text=f"  {self.page_courante.nom}  ", bg="white", fg="black",
            font=("Segoe UI", 9), relief=tk.RAISED, bd=1
        )
        self.lbl_page.pack(side=tk.LEFT, padx=2, pady=1)

    # -----------------------------------------------------------------
    # CONTENEUR DES DIFFÉRENTES FENÊTRES
    # -----------------------------------------------------------------
    def _construire_conteneur_principal(self):
        self.conteneur = tk.Frame(self, bg="#F0F0F0")
        self.conteneur.pack(fill=tk.BOTH, expand=True)

        self.frames_vues = {
            "Grandeurs": self._creer_vue_grandeurs(self.conteneur),
            "Graphe": self._creer_vue_graphe(self.conteneur),
            "Fourier": self._creer_vue_fourier(self.conteneur),
            "Statistique": self._creer_vue_statistique(self.conteneur),
        }

    def _afficher_vue(self, nom_vue):
        self.vue_active = nom_vue
        for nom, frame in self.frames_vues.items():
            frame.pack_forget()
            self.btns_modes[nom].configure(relief=tk.FLAT, bg="#E1E1E1")

        self.frames_vues[nom_vue].pack(fill=tk.BOTH, expand=True)
        self.btns_modes[nom_vue].configure(relief=tk.SUNKEN, bg="#D0E4F5")

        titre_fichier = os.path.basename(getattr(self, "chemin_fichier", "Sans titre"))
        self.title(f"Pygressi - {VERSION} - [{titre_fichier}] - [{nom_vue}]")

        if nom_vue == "Graphe":
            self.actualiser_graphe()
        elif nom_vue == "Fourier":
            self.calculer_fourier()
        elif nom_vue == "Statistique":
            self.calculer_statistiques()

    # =================================================================
    # VUE 1 : GRANDEURS
    # =================================================================
    def _creer_vue_grandeurs(self, parent):
        frame = tk.Frame(parent, bg="#F0F0F0")

        sub_bar = tk.Frame(frame, bg="#E8E8E8", bd=1, relief=tk.RAISED)
        sub_bar.pack(side=tk.TOP, fill=tk.X)

        self.btns_sous_vues = {}
        for nom, icone in [("Paramètres", "📋 Paramètres"), ("Tableau", "▦ Tableau"),
                           ("Expressions", "📝 Expressions"), ("Python", "🐍 Python")]:
            b = tk.Button(
                sub_bar, text=icone, font=("Segoe UI", 12), bg="#E8E8E8", relief=tk.FLAT,
                padx=12, pady=5, command=lambda n=nom: self._afficher_sous_vue_grandeurs(n)
            )
            b.pack(side=tk.LEFT, padx=4, pady=2)
            self.btns_sous_vues[nom] = b

        action_bar = tk.Frame(frame, bg="#F0F0F0", bd=1, relief=tk.GROOVE)
        action_bar.pack(side=tk.TOP, fill=tk.X)

        actions = [
            ("Y+\nAjouter", "#1565C0", self.ajouter_grandeur_dialogue),
            ("?\nSyntaxe", "#0277BD", self.verifier_syntaxe),
            ("✔\nMise à jour", "#2E7D32", self.evaluer_expressions),
            ("📋\nCopier", "#455A64", self.copier_presse_papier),
        ]
        for txt, col, cmd in actions:
            tk.Button(
                action_bar, text=txt, fg=col, font=("Segoe UI", 11, "bold"),
                bg="#F0F0F0", relief=tk.FLAT, width=12, pady=4, command=cmd
            ).pack(side=tk.LEFT, padx=5, pady=4)

        self.btn_angle = tk.Button(
            action_bar, text="90°\nDegré", fg="#00695C", font=("Segoe UI", 11, "bold"),
            bg="#F0F0F0", relief=tk.FLAT, width=12, pady=4, command=self.basculer_angle
        )
        self.btn_angle.pack(side=tk.LEFT, padx=5, pady=4)

        self.zone_sous_vue = tk.Frame(frame, bg="white")
        self.zone_sous_vue.pack(fill=tk.BOTH, expand=True)

        self.sous_frames = {
            "Paramètres": self._creer_sous_vue_parametres(self.zone_sous_vue),
            "Tableau": self._creer_sous_vue_tableau(self.zone_sous_vue),
            "Expressions": self._creer_sous_vue_expressions(self.zone_sous_vue),
            "Python": self._creer_sous_vue_python(self.zone_sous_vue),
        }
        self._afficher_sous_vue_grandeurs("Expressions")
        return frame

    def _afficher_sous_vue_grandeurs(self, nom):
        self.sous_vue_grandeurs = nom
        for k, f in self.sous_frames.items():
            f.pack_forget()
            self.btns_sous_vues[k].configure(relief=tk.FLAT, bg="#E8E8E8", font=("Segoe UI", 12))
        self.sous_frames[nom].pack(fill=tk.BOTH, expand=True)
        self.btns_sous_vues[nom].configure(relief=tk.SUNKEN, bg="white", font=("Segoe UI", 12, "bold"))

    def _creer_sous_vue_expressions(self, parent):
        paned = ttk.PanedWindow(parent, orient=tk.HORIZONTAL)

        gauche = tk.Frame(paned, width=240, bg="#F0F0F0", bd=1, relief=tk.SUNKEN)
        paned.add(gauche, weight=0)

        cats = [("Constantes", "pi, e"), ("Statistique", "moy(Y), ecart(Y)"),
                ("Classiques", "sin, cos, exp, ln"), ("Signal", "diff(Y,X), integ(Y,X)"),
                ("Autres", "abs, sqrt"), ("Grandeurs", "")]
        grid_cat = tk.Frame(gauche, bg="#F0F0F0")
        grid_cat.pack(fill=tk.X, padx=3, pady=3)
        for idx, (nom_c, aide_c) in enumerate(cats):
            b = tk.Button(
                grid_cat, text=nom_c, font=("Segoe UI", 11), width=11, pady=4, relief=tk.GROOVE,
                command=lambda a=aide_c: self._inserer_texte_expr(a) if a else None
            )
            b.grid(row=idx // 2, column=idx % 2, padx=2, pady=2, sticky="ew")

        frame_ops = tk.Frame(gauche, bg="#E0E0E0", bd=1, relief=tk.RAISED)
        frame_ops.pack(fill=tk.X, padx=3, pady=6)
        ops = ["+", "-", "*", "/", "(", ")", "^", "="]
        for idx, op in enumerate(ops):
            tk.Button(
                frame_ops, text=op, font=("Consolas", 13, "bold"), width=4, pady=3,
                command=lambda o=op: self._inserer_texte_expr(o)
            ).grid(row=idx // 4, column=idx % 4, padx=2, pady=2)

        self.listbox_grandeurs = tk.Listbox(gauche, font=("Consolas", 12), bg="white", bd=1)
        self.listbox_grandeurs.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        self.listbox_grandeurs.bind("<Double-Button-1>", self._inserer_grandeur_selectionnee)
        self._maj_liste_grandeurs_sidebar()

        droite = tk.Frame(paned, bg="white")
        paned.add(droite, weight=1)

        self.txt_expressions = tk.Text(
            droite, font=("Consolas", 13), bg="white", fg="black", undo=True, padx=10, pady=10
        )
        self.txt_expressions.pack(fill=tk.BOTH, expand=True)

        return paned

    def _creer_sous_vue_tableau(self, parent):
        frame = tk.Frame(parent, bg="white")
        sy = ttk.Scrollbar(frame, orient=tk.VERTICAL)
        sx = ttk.Scrollbar(frame, orient=tk.HORIZONTAL)
        self.tree_tableau = ttk.Treeview(frame, show="headings", yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.config(command=self.tree_tableau.yview)
        sx.config(command=self.tree_tableau.xview)
        sy.pack(side=tk.RIGHT, fill=tk.Y)
        sx.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree_tableau.pack(fill=tk.BOTH, expand=True)
        return frame

    def _creer_sous_vue_parametres(self, parent):
        frame = tk.Frame(parent, bg="white", padx=15, pady=15)
        tk.Label(frame, text="Paramètres expérimentaux (constantes scalaires) :", font=("Segoe UI", 10, "bold"), bg="white").pack(anchor="w")
        self.txt_parametres = tk.Text(frame, font=("Consolas", 10), height=15, width=60)
        self.txt_parametres.pack(anchor="w", pady=5)
        tk.Button(frame, text="Appliquer les paramètres", command=self.evaluer_expressions).pack(anchor="w", pady=5)
        return frame

    def _creer_sous_vue_python(self, parent):
        frame = tk.Frame(parent, bg="white", padx=10, pady=10)
        tk.Label(frame, text="Console de traitement NumPy / Pandas (variables accessibles : df, np) :", bg="white", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.txt_console_py = tk.Text(frame, font=("Consolas", 10), height=18, bg="#1E1E1E", fg="#D4D4D4", insertbackground="white")
        self.txt_console_py.pack(fill=tk.BOTH, expand=True, pady=5)
        tk.Button(frame, text="▶ Exécuter le script sur les grandeurs", command=self.executer_script_utilisateur).pack(anchor="w")
        return frame

    # =================================================================
    # VUE 2 : GRAPHE & MODÉLISATION
    # =================================================================
    def _creer_vue_graphe(self, parent):
        frame = tk.Frame(parent, bg="#F0F0F0")

        barre_outils = tk.Frame(frame, bg="#F0F0F0", bd=1, relief=tk.RAISED)
        barre_outils.pack(side=tk.TOP, fill=tk.X)

        self.mode_outil_graphe = tk.StringVar(value="Réticule")
        self.panneau_model_visible = False

        outils = [
            ("↖ Outils", self.activer_reticule),
            ("📈 Modél.", self.basculer_panneau_modelisation),
            ("⊞ Coord.", self.ouvrir_dialogue_coordonnees),
            ("⤢ Auto", self.zoom_auto),
            ("🔍 Loupe", self.activer_loupe),
            ("🔎 Zoom ar.", self.zoom_arriere),
            ("📋 Copier gr.", self.copier_graphe),
        ]
        for texte, cmd in outils:
            tk.Button(
                barre_outils, text=texte, font=("Segoe UI", 12), bg="#F0F0F0",
                activebackground="#CCE4F7", relief=tk.FLAT, padx=10, pady=5, command=cmd
            ).pack(side=tk.LEFT, padx=4, pady=3)

        self.var_style_trace = tk.StringVar(value="Courbe seule")
        cb_trace = ttk.Combobox(
            barre_outils, textvariable=self.var_style_trace, state="readonly", width=16,
            font=("Segoe UI", 11),
            values=["Courbe seule", "Courbe + Points", "Points seuls", "Courbe lissée"]
        )
        cb_trace.pack(side=tk.LEFT, padx=10, pady=4)
        cb_trace.bind("<<ComboboxSelected>>", lambda e: self.actualiser_graphe())

        self.lbl_coord = tk.Label(
            barre_outils, text="X = ---   Y = ---", bg="white", relief=tk.SUNKEN,
            width=28, font=("Consolas", 11)
        )
        self.lbl_coord.pack(side=tk.RIGHT, padx=8, pady=4)

        self.barre_grandeurs_graphe = tk.Frame(frame, bg="#F8F8F8", bd=1, relief=tk.GROOVE)
        self.barre_grandeurs_graphe.pack(side=tk.TOP, fill=tk.X)
        self._maj_barre_grandeurs_graphe()

        corps = tk.Frame(frame, bg="white")
        corps.pack(fill=tk.BOTH, expand=True)

        # Languette verticale gauche "Modélisation" pivotée à 90° (comme dans Pygressi)
        languette = tk.Canvas(
            corps, width=28, bg="#E8E8E8", highlightthickness=1,
            highlightbackground="#B0B0B0", cursor="hand2"
        )
        languette.pack(side=tk.LEFT, fill=tk.Y)

        def dessiner_texte_languette(event=None):
            languette.delete("all")
            h = event.height if event else 400
            languette.create_text(
                14, h // 2, text="Modélisation", angle=90,
                font=("Segoe UI", 11, "bold"), fill="#222222"
            )

        languette.bind("<Configure>", dessiner_texte_languette)
        languette.bind("<Button-1>", lambda e: self.basculer_panneau_modelisation())
        languette.bind("<Enter>", lambda e: languette.configure(bg="#D8E6F3"))
        languette.bind("<Leave>", lambda e: languette.configure(bg="#E8E8E8"))

        self.paned_graphe = ttk.PanedWindow(corps, orient=tk.HORIZONTAL)
        self.paned_graphe.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.volet_mod = tk.LabelFrame(self.paned_graphe, text="Modélisation", bg="#F0F0F0", padx=8, pady=8, width=280)

        tk.Label(self.volet_mod, text="Modèles prédéfinis :", bg="#F0F0F0", font=("Segoe UI", 10)).pack(anchor="w")
        cb_mod = ttk.Combobox(self.volet_mod, textvariable=self.var_modele, state="readonly", font=("Segoe UI", 10), values=[
            "Linéaire : a * x + b",
            "Proportionnel : a * x",
            "Parabolique : a * x² + b * x + c",
            "Exponentiel : A * exp(-x / tau) + y0",
            "Puissance : a * x^n",
            "Sinusoïdal : A * sin(2*pi*f*x + phi) + y0",
            "Personnalisé"
        ])
        cb_mod.pack(fill=tk.X, pady=4)
        cb_mod.bind("<<ComboboxSelected>>", self._selection_modele_predefini)

        tk.Label(self.volet_mod, text="Expression y(x) :", bg="#F0F0F0", font=("Segoe UI", 10)).pack(anchor="w", pady=(6, 0))
        tk.Entry(self.volet_mod, textvariable=self.var_expr_modele, font=("Consolas", 11)).pack(fill=tk.X, pady=4)

        tk.Button(self.volet_mod, text="✔ Ajuster le modèle", bg="#2E7D32", fg="white", font=("Segoe UI", 11, "bold"),
                  pady=5, command=self.ajuster_modele).pack(fill=tk.X, pady=8)

        self.txt_res_modele = tk.Text(self.volet_mod, height=14, width=32, font=("Consolas", 10), bg="white")
        self.txt_res_modele.pack(fill=tk.BOTH, expand=True, pady=4)

        zone_plot = tk.Frame(self.paned_graphe, bg="white")
        self.paned_graphe.add(zone_plot, weight=4)

        self.fig, self.ax = plt.subplots(figsize=(8, 5), dpi=100)
        self.fig.patch.set_facecolor("white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=zone_plot)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("motion_notify_event", self._survol_souris)

        self.toolbar_mpl = NavigationToolbar2Tk(self.canvas, zone_plot)
        self.toolbar_mpl.pack_forget()

        return frame

    def _maj_barre_grandeurs_graphe(self):
        for w in self.barre_grandeurs_graphe.winfo_children():
            w.destroy()

        cols = list(self.page_courante.df.columns)
        for col in cols:
            est_y = (col == self.var_y.get())
            est_x = (col == self.var_x.get())
            bg_col = "#D0E4F5" if est_y else ("#E8F5E9" if est_x else "#F8F8F8")
            btn = tk.Button(
                self.barre_grandeurs_graphe, text=col, font=("Segoe UI", 11, "bold" if est_y else "normal"),
                bg=bg_col, relief=tk.GROOVE, padx=10, pady=3,
                command=lambda c=col: self._definir_ordonnee(c)
            )
            btn.bind("<Button-3>", lambda e, c=col: self._definir_abscisse(c))
            btn.pack(side=tk.LEFT, padx=3, pady=2)

        tk.Label(
            self.barre_grandeurs_graphe,
            text="  Cliquer pour définir l'ordonnée ; clic droit pour l'abscisse",
            fg="#555555", bg="#F8F8F8", font=("Segoe UI", 10)
        ).pack(side=tk.LEFT, padx=8)

    def _definir_ordonnee(self, col):
        self.var_y.set(col)
        self._maj_barre_grandeurs_graphe()
        self.actualiser_graphe()

    def _definir_abscisse(self, col):
        self.var_x.set(col)
        self._maj_barre_grandeurs_graphe()
        self.actualiser_graphe()

    def basculer_panneau_modelisation(self):
        if self.panneau_model_visible:
            self.paned_graphe.forget(self.volet_mod)
            self.panneau_model_visible = False
        else:
            self.paned_graphe.insert(0, self.volet_mod, weight=1)
            self.panneau_model_visible = True

    def activer_reticule(self):
        if self.toolbar_mpl.mode == "zoom rect":
            self.toolbar_mpl.zoom()
        self.mode_outil_graphe.set("Réticule")

    def activer_loupe(self):
        self.toolbar_mpl.zoom()
        self.mode_outil_graphe.set("Loupe")

    def zoom_arriere(self):
        self.toolbar_mpl.back()

    def copier_graphe(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        messagebox.showinfo("Copier le graphique", "Graphique prêt.")

    def ouvrir_dialogue_coordonnees(self):
        win = tk.Toplevel(self)
        win.title("Coordonnées")
        win.geometry("300x200")
        win.transient(self)

        cols = list(self.page_courante.df.columns)
        tk.Label(win, text="Abscisse (X) :").pack(anchor="w", padx=15, pady=(10, 0))
        cbx = ttk.Combobox(win, textvariable=self.var_x, values=cols, state="readonly")
        cbx.pack(fill=tk.X, padx=15, pady=4)

        tk.Label(win, text="Ordonnée (Y) :").pack(anchor="w", padx=15, pady=(6, 0))
        cby = ttk.Combobox(win, textvariable=self.var_y, values=cols, state="readonly")
        cby.pack(fill=tk.X, padx=15, pady=4)

        def valider():
            self._maj_barre_grandeurs_graphe()
            self.actualiser_graphe()
            win.destroy()

        tk.Button(win, text="OK", width=10, command=valider).pack(pady=15)

    def actualiser_graphe(self):
        df = self.page_courante.df
        cx, cy = self.var_x.get(), self.var_y.get()
        if df.empty or cx not in df.columns or cy not in df.columns:
            return

        sous_df = df[[cx, cy]].dropna()
        x = sous_df[cx].to_numpy(dtype=float)
        y = sous_df[cy].to_numpy(dtype=float)
        if len(x) == 0:
            return

        self.ax.clear()
        style_choisi = self.var_style_trace.get()

        if style_choisi == "Points seuls":
            self.ax.plot(x, y, "ko", markersize=3.5)
        elif style_choisi == "Courbe + Points":
            self.ax.plot(x, y, "k-o", markersize=3, linewidth=0.9)
        elif style_choisi == "Courbe lissée" and len(x) > 3:
            from scipy.interpolate import make_interp_spline
            idx_tri = np.argsort(x)
            x_tri, y_tri = x[idx_tri], y[idx_tri]
            x_uniq, idx_uniq = np.unique(x_tri, return_index=True)
            y_uniq = y_tri[idx_uniq]
            if len(x_uniq) > 3:
                x_lisse = np.linspace(x_uniq.min(), x_uniq.max(), 800)
                spl = make_interp_spline(x_uniq, y_uniq, k=3)
                self.ax.plot(x_lisse, spl(x_lisse), "k-", linewidth=0.9)
            else:
                self.ax.plot(x, y, "k-", linewidth=0.9)
        else:
            self.ax.plot(x, y, "k-", linewidth=0.9)

        # Ajustement automatique des bornes X et Y aux données réelles (avec 3% de marge)
        xmin, xmax = np.min(x), np.max(x)
        ymin, ymax = np.min(y), np.max(y)
        marge_x = (xmax - xmin) * 0.03 if xmax != xmin else 1.0
        marge_y = (ymax - ymin) * 0.05 if ymax != ymin else 1.0

        self.ax.set_xlim(xmin - marge_x, xmax + marge_x)
        # Pour Y, on garde 0 si les valeurs sont proches de 0 (ex: un spectre), sinon on cadre sur ymin
        bas_y = 0 if (ymin >= 0 and ymin < (ymax - ymin) * 0.15) else (ymin - marge_y)
        self.ax.set_ylim(bas_y, ymax + marge_y)

        # Style des axes façon Pygressi avec flèches parfaitement alignées en coordonnées d'axes
        self.ax.spines["top"].set_visible(False)
        self.ax.spines["right"].set_visible(False)

        self.ax.annotate("", xy=(1.02, 0), xytext=(0, 0), xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=12))
        self.ax.annotate("", xy=(0, 1.03), xytext=(0, 0), xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=12))

        ux = self.page_courante.unites.get(cx, "")
        uy = self.page_courante.unites.get(cy, "")
        label_x = f"{cx}/{ux}" if ux else cx
        label_y = f"{cy}/{uy}" if uy else cy

        self.ax.set_xlabel(label_x, loc="right", fontsize=11)
        self.ax.set_ylabel(label_y, loc="top", rotation=0, fontsize=11)

        # Marges fixes compactes (supprime le grand vide blanc à gauche)
        self.fig.subplots_adjust(left=0.06, right=0.96, top=0.93, bottom=0.08)
        self.canvas.draw()

    def zoom_auto(self):
        self.actualiser_graphe()

    def _survol_souris(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            self.lbl_coord.config(text=f"X = {event.xdata:.4g}   Y = {event.ydata:.4g}")

    # =================================================================
    # VUE 3 : FOURIER
    # =================================================================
    def _creer_vue_fourier(self, parent):
        frame = tk.Frame(parent, bg="white")
        top_f = tk.Frame(frame, bg="#E8E8E8", bd=1, relief=tk.RAISED)
        top_f.pack(side=tk.TOP, fill=tk.X)
        tk.Label(top_f, text="Analyse spectrale (Transformée de Fourier rapide FFT)", bg="#E8E8E8", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=8, pady=4)
        tk.Button(top_f, text="Recalculer le spectre", command=self.calculer_fourier).pack(side=tk.LEFT, padx=8)

        self.fig_fft, self.ax_fft = plt.subplots(figsize=(7, 5), dpi=100)
        self.canvas_fft = FigureCanvasTkAgg(self.fig_fft, master=frame)
        self.canvas_fft.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return frame

    # =================================================================
    # VUE 4 : STATISTIQUE
    # =================================================================
    def _creer_vue_statistique(self, parent):
        frame = tk.Frame(parent, bg="white")
        paned = ttk.PanedWindow(frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        self.txt_stats = tk.Text(paned, font=("Consolas", 10), width=35, padx=10, pady=10)
        paned.add(self.txt_stats, weight=1)

        zone_hist = tk.Frame(paned, bg="white")
        paned.add(zone_hist, weight=3)
        self.fig_stat, self.ax_stat = plt.subplots(figsize=(6, 5), dpi=100)
        self.canvas_stat = FigureCanvasTkAgg(self.fig_stat, master=zone_hist)
        self.canvas_stat.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return frame

    # =================================================================
    # LOGIQUE MÉTIER & CALCULS
    # =================================================================
    def _maj_liste_grandeurs_sidebar(self):
        self.listbox_grandeurs.delete(0, tk.END)
        for item in ["i", "Npoints", "[i]", "[i+1]", "[i-1]"]:
            self.listbox_grandeurs.insert(tk.END, item)
        for col in self.page_courante.df.columns:
            self.listbox_grandeurs.insert(tk.END, col)

    def _inserer_texte_expr(self, texte):
        self.txt_expressions.insert(tk.INSERT, texte)
        self.txt_expressions.focus_set()

    def _inserer_grandeur_selectionnee(self, event):
        sel = self.listbox_grandeurs.curselection()
        if sel:
            self._inserer_texte_expr(self.listbox_grandeurs.get(sel[0]))

    def basculer_angle(self):
        self.mode_angle = "Radian" if self.mode_angle == "Degré" else "Degré"
        icone = "90°\nDegré" if self.mode_angle == "Degré" else "π\nRadian"
        self.btn_angle.config(text=icone)

    def nouveau_fichier(self):
        self.page_courante = PageExperience("Page 1")
        self.txt_expressions.delete("1.0", tk.END)
        self.lbl_page.config(text="  Page 1  ")
        self._maj_interface_donnees()

    def ouvrir_fichier(self):
        filepath = filedialog.askopenfilename(
            title="Ouvrir un fichier Pygressi ou de mesures",
            filetypes=[("Fichiers Pygressi", "*.rw3"), ("Fichiers CSV / Texte", "*.csv *.txt"), ("Tous", "*.*")]
        )
        if not filepath:
            return
        try:
            self.chemin_fichier = filepath
            if filepath.lower().endswith(".rw3"):
                self.page_courante = parser_fichier_rw3(filepath)
            else:
                df = pd.read_csv(filepath, sep=None, engine="python")
                self.page_courante = PageExperience(os.path.splitext(os.path.basename(filepath))[0])
                self.page_courante.df = df
                self.page_courante.unites = {c: "" for c in df.columns}
                self.page_courante.expressions_texte = ""

            self.lbl_page.config(text=f"  {self.page_courante.nom}  ")
            self.txt_expressions.delete("1.0", tk.END)
            self.txt_expressions.insert("1.0", self.page_courante.expressions_texte)
            self._maj_interface_donnees()
            self._afficher_vue(self.vue_active)
        except Exception as e:
            messagebox.showerror("Erreur d'ouverture", f"Impossible de charger le fichier :\n{e}")

    def enregistrer_sous(self):
        if self.page_courante.df.empty and not self.txt_expressions.get("1.0", tk.END).strip():
            messagebox.showwarning("Enregistrer sous", "Aucune donnée à enregistrer.")
            return

        self.page_courante.expressions_texte = self.txt_expressions.get("1.0", tk.END).strip()

        path = filedialog.asksaveasfilename(
            title="Enregistrer sous",
            defaultextension=".rw3",
            initialfile=f"{self.page_courante.nom}.rw3",
            filetypes=[
                ("Fichier Pygressi (*.rw3)", "*.rw3"),
                ("Fichier CSV (*.csv)", "*.csv")
            ]
        )
        if not path:
            return

        try:
            if path.lower().endswith(".rw3"):
                ecrire_fichier_rw3(path, self.page_courante)
            else:
                self.page_courante.df.to_csv(path, sep=";", index=False, encoding="latin-1")

            self.chemin_fichier = path
            self.title(f"Pygressi [{os.path.basename(path)}] - [{self.vue_active}]")
            messagebox.showinfo("Enregistrement", f"Fichier enregistré :\n{os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Erreur d'enregistrement", f"Impossible d'enregistrer le fichier :\n{e}")

    def _maj_interface_donnees(self):
        df = self.page_courante.df
        self._maj_liste_grandeurs_sidebar()

        self.tree_tableau.delete(*self.tree_tableau.get_children())
        self.tree_tableau["columns"] = list(df.columns)
        for col in df.columns:
            u = self.page_courante.unites.get(col, "")
            titre = f"{col} ({u})" if u else col
            self.tree_tableau.heading(col, text=titre)
            self.tree_tableau.column(col, width=100, anchor=tk.CENTER)
        for _, row in df.iterrows():
            self.tree_tableau.insert("", tk.END, values=[f"{v:.5g}" if isinstance(v, float) else v for v in row])

        cols = list(df.columns)
        if len(cols) >= 2:
            self.var_x.set(cols[0])
            self.var_y.set(cols[1])
        elif len(cols) == 1:
            self.var_x.set(cols[0])
            self.var_y.set(cols[0])
        self._maj_barre_grandeurs_graphe()

    def ajouter_grandeur_dialogue(self):
        nom = simpledialog.askstring("Nouvelle grandeur", "Nom de la grandeur :")
        if not nom:
            return
        expr = simpledialog.askstring("Expression", f"Expression de {nom} :")
        if expr:
            self.txt_expressions.insert(tk.END, f"\n{nom} = {expr}")
            self.evaluer_expressions()

    def verifier_syntaxe(self):
        try:
            self.evaluer_expressions(silencieux=True)
            messagebox.showinfo("Syntaxe", "Syntaxe correcte. Toutes les expressions sont valides.")
        except Exception as e:
            messagebox.showerror("Erreur de syntaxe", str(e))

    def evaluer_expressions(self, silencieux=False):
        df = self.page_courante.df
        if df.empty:
            return

        env = {
            "np": np, "sin": (lambda x: np.sin(np.radians(x)) if self.mode_angle == "Degré" else np.sin(x)),
            "cos": (lambda x: np.cos(np.radians(x)) if self.mode_angle == "Degré" else np.cos(x)),
            "tan": (lambda x: np.tan(np.radians(x)) if self.mode_angle == "Degré" else np.tan(x)),
            "exp": np.exp, "ln": np.log, "log": np.log10, "sqrt": np.sqrt, "abs": np.abs,
            "pi": np.pi, "e": np.e, "i": np.arange(len(df)), "Npoints": len(df),
            "diff": lambda y, x: np.gradient(y, x),
            "integ": lambda y, x: np.cumsum(np.insert(0.5 * (y[1:] + y[:-1]) * np.diff(x), 0, 0)),
            "moy": np.mean, "ecart": np.std
        }
        for col in df.columns:
            env[col] = df[col].to_numpy(dtype=float)

        lignes = (self.txt_parametres.get("1.0", tk.END) + "\n" + self.txt_expressions.get("1.0", tk.END)).splitlines()
        try:
            for ligne in lignes:
                l = ligne.strip()
                if not l or l.startswith("'") or "=" not in l:
                    continue
                nom_var, formule = [p.strip() for p in l.split("=", 1)]
                formule_py = formule.replace("^", "**")
                res = eval(formule_py, {"__builtins__": {}}, env)
                env[nom_var] = res
                if isinstance(res, np.ndarray) and len(res) == len(df):
                    df[nom_var] = res
                    if nom_var not in self.page_courante.unites:
                        self.page_courante.unites[nom_var] = ""
                else:
                    self.page_courante.parametres[nom_var] = res

            self._maj_interface_donnees()
            if not silencieux:
                messagebox.showinfo("Mise à jour", "Grandeurs recalculées avec succès.")
        except Exception as e:
            if silencieux:
                raise e
            messagebox.showerror("Erreur de calcul", f"Erreur dans l'expression :\n{e}")

    def executer_script_utilisateur(self):
        code = self.txt_console_py.get("1.0", tk.END)
        try:
            exec(code, {"df": self.page_courante.df, "np": np})
            self._maj_interface_donnees()
            messagebox.showinfo("Python", "Script exécuté et tableau mis à jour.")
        except Exception as e:
            messagebox.showerror("Erreur Python", str(e))

    def _selection_modele_predefini(self, event):
        choix = self.var_modele.get()
        mapping = {
            "Linéaire : a * x + b": "a * x + b",
            "Proportionnel : a * x": "a * x",
            "Parabolique : a * x² + b * x + c": "a * x^2 + b * x + c",
            "Exponentiel : A * exp(-x / tau) + y0": "A * exp(-x / tau) + y0",
            "Puissance : a * x^n": "a * x^n",
            "Sinusoïdal : A * sin(2*pi*f*x + phi) + y0": "A * sin(2*pi*f*x + phi) + y0",
        }
        if choix in mapping:
            self.var_expr_modele.set(mapping[choix])

    def ajuster_modele(self):
        df = self.page_courante.df
        cx, cy = self.var_x.get(), self.var_y.get()
        if df.empty or cx not in df.columns or cy not in df.columns:
            return

        sous_df = df[[cx, cy]].dropna()
        x_data = sous_df[cx].to_numpy(dtype=float)
        y_data = sous_df[cy].to_numpy(dtype=float)
        expr_str = self.var_expr_modele.get().replace("^", "**")

        mots = set(re.findall(r"\b[a-zA-Z_]\w*\b", expr_str))
        reserves = {"x", "sin", "cos", "tan", "exp", "log", "ln", "sqrt", "abs", "pi", "e"}
        params = sorted(list(mots - reserves))

        if not params:
            messagebox.showwarning("Modèle", "Aucun paramètre à ajuster détecté (utilisez x comme variable).")
            return

        env_math = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
                    "ln": np.log, "log": np.log10, "sqrt": np.sqrt, "abs": np.abs, "pi": np.pi, "e": np.e}

        def func_modele(x, *args):
            local_env = dict(env_math)
            local_env["x"] = x
            for p_nom, p_val in zip(params, args):
                local_env[p_nom] = p_val
            return eval(expr_str, {"__builtins__": {}}, local_env)

        try:
            p0 = [1.0] * len(params)
            popt, pcov = curve_fit(func_modele, x_data, y_data, p0=p0, maxfev=15000)
            perr = np.sqrt(np.diag(pcov))

            y_pred = func_modele(x_data, *popt)
            ss_res = np.sum((y_data - y_pred) ** 2)
            ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 1.0

            self.txt_res_modele.delete("1.0", tk.END)
            self.txt_res_modele.insert(tk.END, f"Modèle : {self.var_expr_modele.get()}\n")
            self.txt_res_modele.insert(tk.END, "-" * 30 + "\n")
            for p, v, err in zip(params, popt, perr):
                self.txt_res_modele.insert(tk.END, f"{p} = {v:.4g} ± {err:.2g}\n")
            self.txt_res_modele.insert(tk.END, "-" * 30 + "\n")
            self.txt_res_modele.insert(tk.END, f"R² = {r2:.5f}\n")

            self.actualiser_graphe()
            x_lisse = np.linspace(np.min(x_data), np.max(x_data), 500)
            self.ax.plot(x_lisse, func_modele(x_lisse, *popt), "r-", linewidth=1.2, label="Modèle")
            self.ax.legend()
            self.canvas.draw()
        except Exception as e:
            messagebox.showerror("Échec de l'ajustement", f"Impossible d'ajuster le modèle :\n{e}")

    def calculer_fourier(self):
        df = self.page_courante.df
        cx, cy = self.var_x.get(), self.var_y.get()
        if df.empty or cx not in df.columns or cy not in df.columns:
            return
        sous_df = df[[cx, cy]].dropna()
        t = sous_df[cx].to_numpy(dtype=float)
        y = sous_df[cy].to_numpy(dtype=float)
        if len(t) < 4:
            return
        dt = np.mean(np.diff(t))
        if dt <= 0:
            return
        freqs = rfftfreq(len(y), d=dt)
        amps = np.abs(rfft(y - np.mean(y))) * 2 / len(y)

        self.ax_fft.clear()
        self.ax_fft.stem(freqs, amps, basefmt=" ")
        self.ax_fft.set_xlabel("Fréquence (Hz)")
        self.ax_fft.set_ylabel(f"Amplitude de {cy}")
        self.ax_fft.set_title("Spectre de Fourier")
        self.ax_fft.grid(True, linestyle="--", alpha=0.6)
        self.canvas_fft.draw()

    def calculer_statistiques(self):
        df = self.page_courante.df
        cy = self.var_y.get()
        if df.empty or cy not in df.columns:
            return
        y = df[cy].dropna().to_numpy(dtype=float)
        self.txt_stats.delete("1.0", tk.END)
        self.txt_stats.insert(tk.END, f"Statistiques sur : {cy}\n")
        self.txt_stats.insert(tk.END, "=" * 30 + "\n")
        self.txt_stats.insert(tk.END, f"Nombre de points : {len(y)}\n")
        self.txt_stats.insert(tk.END, f"Moyenne          : {np.mean(y):.5g}\n")
        self.txt_stats.insert(tk.END, f"Écart-type (σ)   : {np.std(y, ddof=1):.5g}\n")
        self.txt_stats.insert(tk.END, f"Minimum          : {np.min(y):.5g}\n")
        self.txt_stats.insert(tk.END, f"Maximum          : {np.max(y):.5g}\n")
        self.txt_stats.insert(tk.END, f"Médiane          : {np.median(y):.5g}\n")

        self.ax_stat.clear()
        self.ax_stat.hist(y, bins="auto", color="#1E5AA8", edgecolor="black", alpha=0.8)
        self.ax_stat.set_xlabel(cy)
        self.ax_stat.set_ylabel("Effectif")
        self.ax_stat.set_title(f"Histogramme de répartition ({cy})")
        self.ax_stat.grid(True, linestyle="--", alpha=0.6)
        self.canvas_stat.draw()

    def renommer_page(self):
        nouveau = simpledialog.askstring("Renommer la page", "Nom de la page :", initialvalue=self.page_courante.nom)
        if nouveau:
            self.page_courante.nom = nouveau
            self.lbl_page.config(text=f"  {nouveau}  ")

    def copier_presse_papier(self):
        self.clipboard_clear()
        self.clipboard_append(self.txt_res_modele.get("1.0", tk.END))
        messagebox.showinfo("Copier", "Résultats copiés dans le presse-papiers.")

if __name__ == "__main__":
    app = PygressiApp()
    splash.destroy()
    root_temp.mainloop()