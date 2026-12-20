import streamlit as st
import pandas as pd
import pulp as lp
import numpy as np
import base64
import os
import re

# ==============================================================================
# 1. CONFIGURATION & PAGE SETUP
# ==============================================================================
st.set_page_config(page_title="🏈 Pro NFL DFS Optimizer", layout="wide")

# DK Roster Rules
ROSTER_SIZE = 9
SALARY_CAP = 50000
POSITIONS = {
    'QB': (1, 1),
    'RB': (2, 3),
    'WR': (3, 4),
    'TE': (1, 2),
    'DST': (1, 1)
}

# Empirical NFL DFS positional correlations (same-team & opposing-team)
SAME_TEAM_CORR = {
    ('QB', 'QB'): -0.20,
    ('QB', 'RB1'): 0.37, ('QB', 'RB2'): 0.24,
    ('QB', 'WR1'): 0.54, ('QB', 'WR2'): 0.48, ('QB', 'WR3'): 0.30,
    ('QB', 'TE1'): 0.47, ('QB', 'TE2'): 0.25,
    ('QB', 'DST'): 0.06,
    ('RB1', 'RB2'): 0.08, ('RB2', 'RB2'): 0.00,
    ('RB1', 'WR1'): 0.25, ('RB1', 'WR2'): 0.24, ('RB1', 'WR3'): 0.12,
    ('RB1', 'TE1'): 0.21, ('RB1', 'TE2'): 0.10, ('RB1', 'DST'): 0.11,
    ('RB2', 'WR1'): 0.13, ('RB2', 'WR2'): 0.11, ('RB2', 'WR3'): 0.08,
    ('RB2', 'TE1'): 0.15, ('RB2', 'TE2'): 0.08, ('RB2', 'DST'): 0.09,
    ('WR1', 'WR2'): 0.18, ('WR1', 'WR3'): 0.10,
    ('WR1', 'TE1'): 0.21, ('WR1', 'TE2'): 0.10, ('WR1', 'DST'): 0.05,
    ('WR2', 'WR3'): 0.10,
    ('WR2', 'TE1'): 0.18, ('WR2', 'TE2'): 0.09, ('WR2', 'DST'): 0.03,
    ('WR3', 'WR3'): 0.05, ('WR3', 'TE1'): 0.10, ('WR3', 'TE2'): 0.05, ('WR3', 'DST'): 0.02,
    ('TE1', 'TE2'): 0.05, ('TE1', 'DST'): 0.01,
    ('TE2', 'TE2'): 0.02, ('TE2', 'DST'): 0.00,
}

OPP_TEAM_CORR = {
    ('QB', 'QB'): 0.48,
    ('QB', 'RB1'): 0.33, ('QB', 'RB2'): 0.20,
    ('QB', 'WR1'): 0.33, ('QB', 'WR2'): 0.33, ('QB', 'WR3'): 0.18,
    ('QB', 'TE1'): 0.32, ('QB', 'TE2'): 0.16,
    ('QB', 'DST'): -0.17,
    ('RB1', 'RB1'): 0.23, ('RB1', 'RB2'): 0.12,
    ('RB1', 'WR1'): 0.24, ('RB1', 'WR2'): 0.23, ('RB1', 'WR3'): 0.13,
    ('RB1', 'TE1'): 0.25, ('RB1', 'TE2'): 0.12, ('RB1', 'DST'): -0.12,
    ('RB2', 'RB2'): 0.11,
    ('RB2', 'WR1'): 0.15, ('RB2', 'WR2'): 0.15, ('RB2', 'WR3'): 0.08,
    ('RB2', 'TE1'): 0.15, ('RB2', 'TE2'): 0.08, ('RB2', 'DST'): -0.04,
    ('WR1', 'WR1'): 0.25, ('WR1', 'WR2'): 0.23, ('WR1', 'WR3'): 0.13,
    ('WR1', 'TE1'): 0.22, ('WR1', 'TE2'): 0.11, ('WR1', 'DST'): -0.05,
    ('WR2', 'WR2'): 0.23, ('WR2', 'WR3'): 0.13,
    ('WR2', 'TE1'): 0.23, ('WR2', 'TE2'): 0.11, ('WR2', 'DST'): -0.05,
    ('WR3', 'WR3'): 0.08, ('WR3', 'TE1'): 0.12, ('WR3', 'TE2'): 0.06, ('WR3', 'DST'): -0.02,
    ('TE1', 'TE1'): 0.23, ('TE1', 'TE2'): 0.10, ('TE1', 'DST'): -0.01,
    ('TE2', 'TE2'): 0.05, ('TE2', 'DST'): 0.00,
    ('DST', 'DST'): -0.05,
}

COND_RULE_TYPES = [
    "IF ANY of [Triggers] → AT LEAST N of [Targets]",
    "IF ANY of [Triggers] → AT MOST N of [Targets]",
    "AT MOST N of [Targets] UNLESS [Exceptions]",
    "AT MOST N of [Targets]",
    "AT LEAST N of [Targets]",
]

# Session state initialization
if 'exposure_counts' not in st.session_state:
    st.session_state.exposure_counts = {}
if 'player_data' not in st.session_state:
    st.session_state.player_data = None
if 'exclusion_rules' not in st.session_state:
    st.session_state.exclusion_rules = []
if 'custom_groups' not in st.session_state:
    st.session_state.custom_groups = []
if 'group_counts' not in st.session_state:
    st.session_state.group_counts = {}
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'last_opt_metric' not in st.session_state:
    st.session_state.last_opt_metric = "Projection"
if 'game_rule_overrides' not in st.session_state:
    st.session_state.game_rule_overrides = {}
if 'team_rule_overrides' not in st.session_state:
    st.session_state.team_rule_overrides = {}
if 'conditional_rules' not in st.session_state:
    st.session_state.conditional_rules = []


# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================

def _parse_opponent(team_val, opp_val):
    tm = str(team_val).strip().upper()
    raw = str(opp_val).strip().upper()
    if not raw or raw in ('NAN', 'NONE'):
        return ''
    match = re.search(r'([A-Z]{2,4})\s*@\s*([A-Z]{2,4})', raw)
    if match:
        t1, t2 = match.group(1), match.group(2)
        return t2 if t1 == tm else t1
    cleaned = re.sub(r'^(VS\.?|V\.?|@)\s*', '', raw)
    return cleaned.split()[0] if cleaned else ''


def apply_projection_boost(df, idx, boost_pct):
    """Apply a percentage boost/reduction from baseline projections and scale Floor/Ceiling/Value."""
    boost_pct = int(np.clip(round(float(boost_pct)), -90, 200))
    mult = 1.0 + (boost_pct / 100.0)
    base_proj = float(df.at[idx, 'Base_Projection'])
    base_flr = float(df.at[idx, 'Base_Floor'])
    base_ceil = float(df.at[idx, 'Base_Ceiling'])
    sal = float(df.at[idx, 'Salary'])

    new_proj = round(max(0.0, base_proj * mult), 2)
    df.at[idx, 'Boost (%)'] = boost_pct
    df.at[idx, 'Projection'] = new_proj
    df.at[idx, 'Floor'] = round(max(0.0, base_flr * mult), 2)
    df.at[idx, 'Ceiling'] = round(max(0.0, base_ceil * mult), 2)
    df.at[idx, 'Value'] = round(new_proj / (sal / 1000.0), 2) if sal > 0 else 0.0


def apply_direct_projection(df, idx, new_proj):
    """Apply a direct projection edit and sync Boost (%), Floor, Ceiling, and Value."""
    new_proj = round(max(0.0, float(new_proj)), 2)
    base_proj = float(df.at[idx, 'Base_Projection'])
    base_flr = float(df.at[idx, 'Base_Floor'])
    base_ceil = float(df.at[idx, 'Base_Ceiling'])
    sal = float(df.at[idx, 'Salary'])

    df.at[idx, 'Projection'] = new_proj
    if base_proj > 0:
        mult = new_proj / base_proj
        boost_pct = int(round((mult - 1.0) * 100.0))
        df.at[idx, 'Boost (%)'] = int(np.clip(boost_pct, -90, 200))
        df.at[idx, 'Floor'] = round(max(0.0, base_flr * mult), 2)
        df.at[idx, 'Ceiling'] = round(max(0.0, base_ceil * mult), 2)
    else:
        df.at[idx, 'Boost (%)'] = 0
        df.at[idx, 'Floor'] = new_proj
        df.at[idx, 'Ceiling'] = new_proj
    df.at[idx, 'Value'] = round(new_proj / (sal / 1000.0), 2) if sal > 0 else 0.0


def reset_all_projections(df):
    """Restore all players to their original CSV baseline projections."""
    df['Boost (%)'] = 0
    df['Projection'] = df['Base_Projection'].copy()
    df['Floor'] = df['Base_Floor'].copy()
    df['Ceiling'] = df['Base_Ceiling'].copy()
    df['Value'] = df['Base_Value'].copy()


def load_and_clean_data(file_or_path):
    try:
        preview = pd.read_csv(file_or_path, nrows=20, header=None, encoding='utf-8-sig')
        header_row_idx = None

        for i, row in preview.iterrows():
            row_values = [str(x).strip() for x in row.values if pd.notna(x)]
            if "Player" in row_values or "Name + ID" in row_values or "DK Pos" in row_values or "Position" in row_values:
                header_row_idx = i
                break

        if header_row_idx is None:
            st.error("Could not detect a valid header row. Ensure your CSV has headers like 'Player' or 'Name + ID'.")
            return None

        if hasattr(file_or_path, 'seek'):
            file_or_path.seek(0)

        df = pd.read_csv(file_or_path, header=header_row_idx, encoding='utf-8-sig')
        df.columns = df.columns.str.strip()

        field_candidates = {
            'Name': ['Name', 'Player', 'Player Name', 'player', 'Name + ID'],
            'Position': ['Position', 'DK Pos', 'Pos', 'Roster Position'],
            'Team': ['Team', 'TeamAbbrev', 'Team Abbrev', 'team'],
            'Opp': ['Opp', 'Opponent', 'Game Info', 'Matchup'],
            'Salary': ['Salary', 'DK Salary', 'salary'],
            'Projection': ['Projection', 'DK Proj', 'Proj', 'Fpts', 'Median', 'fpts', 'AvgPointsPerGame'],
            'Floor': ['Floor', 'DK Floor', 'floor'],
            'Ceiling': ['Ceiling', 'DK Ceiling', 'ceiling'],
            'Value': ['Value', 'DK Value', 'value'],
            'Small_Field_Own': ['Small_Field_Own', 'Small Field', 'SmallField', 'SE Own', 'Cash Own'],
            'Large_Field_Own': ['Large_Field_Own', 'Large Field', 'LargeField', 'GPP Own', 'Ownership', '% Drafted'],
            'ID': ['ID', 'id', 'Id', 'Player ID', 'DK ID']
        }

        rename_dict = {}
        missing_fields = []

        for internal_col, candidates in field_candidates.items():
            matched = False
            for candidate in candidates:
                if candidate in df.columns:
                    rename_dict[candidate] = internal_col
                    matched = True
                    break
            if not matched:
                if internal_col in ['Small_Field_Own', 'Large_Field_Own', 'Floor', 'Ceiling', 'Value']:
                    df[internal_col] = 0.0
                elif internal_col == 'ID':
                    df['ID'] = df.index.astype(str)
                elif internal_col == 'Opp':
                    df['Opp'] = ''
                else:
                    missing_fields.append(internal_col)

        if missing_fields:
            st.error(f"Could not find matching columns for: {', '.join(missing_fields)}")
            return None

        df = df.rename(columns=rename_dict)

        if 'ID' not in rename_dict.values() and 'Name' in df.columns and df['Name'].astype(str).str.contains(r'\(\d+\)').any():
            df['ID'] = df['Name'].str.extract(r'\((\d+)\)')
            df['Name'] = df['Name'].str.replace(r'\s*\(\d+\)', '', regex=True)

        df['ID'] = df['ID'].astype(str)
        df['Salary'] = df['Salary'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False).str.strip()
        df['Salary'] = pd.to_numeric(df['Salary'], errors='coerce').fillna(0)
        df['Projection'] = pd.to_numeric(df['Projection'], errors='coerce').fillna(0)

        for numeric_col in ['Floor', 'Ceiling', 'Value']:
            df[numeric_col] = pd.to_numeric(df[numeric_col], errors='coerce').fillna(0)

        if (df['Floor'] == 0).all():
            df['Floor'] = df['Projection']
        if (df['Ceiling'] == 0).all():
            df['Ceiling'] = df['Projection']
        if (df['Value'] == 0).all():
            df['Value'] = np.where(df['Salary'] > 0, df['Projection'] / (df['Salary'] / 1000), 0)

        for own_col in ['Small_Field_Own', 'Large_Field_Own']:
            df[own_col] = df[own_col].astype(str).str.replace('%', '', regex=False).str.strip()
            df[own_col] = pd.to_numeric(df[own_col], errors='coerce').fillna(0)

        df['Position'] = df['Position'].astype(str).str.strip().str.upper()
        df['Position'] = df['Position'].replace({'D/ST': 'DST', 'DEF': 'DST', 'D': 'DST', 'DEFENSE': 'DST'})
        df['Position'] = df['Position'].apply(lambda x: x.split('/')[0] if '/' in x else x)

        df['Team'] = df['Team'].astype(str).str.strip().str.upper()
        df['Opp'] = [_parse_opponent(tm, op) for tm, op in zip(df['Team'], df['Opp'])]

        df['Base_Projection'] = df['Projection'].copy()
        df['Base_Floor'] = df['Floor'].copy()
        df['Base_Ceiling'] = df['Ceiling'].copy()
        df['Base_Value'] = df['Value'].copy()
        df['Boost (%)'] = 0

        df['Lock'] = False
        df['Exclude'] = False
        df['Max Exposure (%)'] = 100
        df['Min Exposure (%)'] = 0

        valid_pos = ['QB', 'RB', 'WR', 'TE', 'DST']
        df = df[df['Position'].isin(valid_pos)].reset_index(drop=True)

        missing_pos = [p for p in valid_pos if p not in df['Position'].unique()]
        if missing_pos:
            st.warning(f"⚠️ Missing required positions in CSV: {', '.join(missing_pos)}. Optimization will fail until added.")

        st.session_state.exposure_counts = {pid: 0 for pid in df['ID'].tolist()}
        return df

    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def download_csv(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="DK_upload_lineups.csv">Download DK Upload CSV</a>'


def get_sorted_lineup_df(df, lineup_ids):
    lineup_df = df.loc[lineup_ids].copy()
    pos_map = {'QB': 1, 'RB': 2, 'WR': 3, 'TE': 4, 'DST': 7}
    lineup_df['Pos_Rank'] = lineup_df['Position'].map(pos_map)
    lineup_df['Secondary_Sort'] = 0

    for pos, limit in [('RB', 2), ('WR', 3), ('TE', 1)]:
        pos_df = lineup_df[lineup_df['Position'] == pos].sort_values(by='Projection', ascending=False)
        if not pos_df.empty:
            lineup_df.loc[pos_df.index[:limit], 'Secondary_Sort'] = 1

    flex_mask = (lineup_df['Position'].isin(['RB', 'WR', 'TE'])) & (lineup_df['Secondary_Sort'] == 0)
    if flex_mask.any():
        lineup_df.loc[flex_mask, 'Position'] = 'FLEX'
        lineup_df.loc[flex_mask, 'Pos_Rank'] = 6

    return lineup_df.sort_values(by=['Pos_Rank', 'Secondary_Sort', 'Projection'], ascending=[True, False, False]).reset_index(drop=True)


def format_dk_csv_lineup(lineup_df):
    dk_template_cols = ['QB', 'RB', 'RB', 'WR', 'WR', 'WR', 'TE', 'FLEX', 'DST']
    try:
        pos_map = {pos: [] for pos in ['QB', 'RB', 'WR', 'TE', 'DST', 'FLEX']}
        for _, row in lineup_df.iterrows():
            pos_map[row['Position']].append(row['ID'])

        row = []
        row.extend(pos_map['QB'][:1])
        row.extend(pos_map['RB'][:2])
        row.extend(pos_map['WR'][:3])
        row.extend(pos_map['TE'][:1])
        row.extend(pos_map['FLEX'][:1])
        row.extend(pos_map['DST'][:1])

        return pd.DataFrame([row], columns=dk_template_cols)
    except Exception:
        return pd.DataFrame([], columns=dk_template_cols)


def summarize_lineup_stack(lineup_df):
    qb_rows = lineup_df[lineup_df['Position'] == 'QB']
    if qb_rows.empty:
        return ""
    qb_row = qb_rows.iloc[0]
    qb_tm = qb_row['Team']
    qb_opp = qb_row['Opp'] if 'Opp' in qb_row else ''

    teammates = lineup_df[(lineup_df['Team'] == qb_tm) & (lineup_df['Position'].isin(['WR', 'TE', 'RB', 'FLEX']))]
    tm_names = [n.split()[-1] for n in teammates['Name'].tolist()]
    stack_str = f"{qb_tm} QB + {len(tm_names)} ({', '.join(tm_names)})" if tm_names else f"{qb_tm} Naked QB"

    bb_str = ""
    if qb_opp:
        opps = lineup_df[(lineup_df['Team'] == qb_opp) & (lineup_df['Position'].isin(['WR', 'TE', 'RB', 'FLEX']))]
        if not opps.empty:
            opp_names = [n.split()[-1] for n in opps['Name'].tolist()]
            bb_str = f" · Bring-Back: {qb_opp} ({', '.join(opp_names)})"

    return f"Stack: **{stack_str}**{bb_str}"


def build_slate_matchups(df):
    """Return sorted matchup list and team->game_key mapping."""
    valid_teams = set(df['Team'].unique())
    team_to_opp = {}
    for tm, grp in df.groupby('Team'):
        opps = [o for o in grp['Opp'].unique() if o and o != tm]
        team_to_opp[tm] = opps[0] if opps else ''

    matchups = {}
    team_to_game = {}
    for tm in sorted(valid_teams):
        op = team_to_opp.get(tm, '')
        if op and op in valid_teams:
            pair = tuple(sorted((tm, op)))
            g_key = f"{pair[0]} vs {pair[1]}"
            matchups[g_key] = list(pair)
        else:
            g_key = f"{tm} vs {op}" if op else tm
            matchups[g_key] = [tm]
        team_to_game[tm] = g_key

    ordered_games = sorted(matchups.keys())
    return ordered_games, matchups, team_to_game, team_to_opp


def _lookup_corr(table, r1, r2):
    if (r1, r2) in table:
        return table[(r1, r2)]
    return table.get((r2, r1), 0.0)


def assign_correlation_roles(df):
    """Assign depth-chart roles (QB, RB1/RB2, WR1/WR2/WR3, TE1/TE2, DST) per team."""
    roles = pd.Series(index=df.index, dtype=object)
    ranked = df.sort_values(['Projection', 'Salary'], ascending=[False, False])

    for (_, pos), grp in ranked.groupby(['Team', 'Position'], sort=False):
        idxs = grp.index.tolist()
        for rank, idx in enumerate(idxs):
            if pos == 'QB':
                roles.at[idx] = 'QB'
            elif pos == 'DST':
                roles.at[idx] = 'DST'
            elif pos == 'RB':
                roles.at[idx] = 'RB1' if rank == 0 else 'RB2'
            elif pos == 'WR':
                roles.at[idx] = 'WR1' if rank == 0 else ('WR2' if rank == 1 else 'WR3')
            elif pos == 'TE':
                roles.at[idx] = 'TE1' if rank == 0 else 'TE2'
            else:
                roles.at[idx] = pos
    return roles


def build_game_cholesky_blocks(df, correlation_pct):
    """Precompute positive-definite Cholesky factors per game block for fast correlated draws."""
    corr_scale = float(correlation_pct) / 100.0
    if corr_scale <= 0.0:
        return None

    roles = assign_correlation_roles(df)
    teams = df['Team'].astype(str).str.strip().str.upper()
    opps = df['Opp'].astype(str).str.strip().str.upper()
    valid_teams = set(teams.unique())

    game_groups = {}
    for idx in df.index:
        tm = teams.at[idx]
        op = opps.at[idx]
        if op and op not in ('NAN', 'NONE') and op in valid_teams and op != tm:
            g_key = tuple(sorted((tm, op)))
        else:
            g_key = (tm,)
        game_groups.setdefault(g_key, []).append(idx)

    blocks = []
    for idxs in game_groups.values():
        m = len(idxs)
        if m == 1:
            blocks.append((idxs, np.array([[1.0]])))
            continue

        C = np.eye(m, dtype=float)
        for a in range(m):
            ia = idxs[a]
            tm_a, role_a = teams.at[ia], roles.at[ia]
            for b in range(a + 1, m):
                ib = idxs[b]
                tm_b, role_b = teams.at[ib], roles.at[ib]
                table = SAME_TEAM_CORR if tm_a == tm_b else OPP_TEAM_CORR
                rho = _lookup_corr(table, role_a, role_b) * corr_scale
                C[a, b] = rho
                C[b, a] = rho

        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 1e-6)
        C_psd = (eigvecs * eigvals) @ eigvecs.T
        diag_sqrt = np.sqrt(np.diag(C_psd))
        C_psd = C_psd / np.outer(diag_sqrt, diag_sqrt)

        try:
            L = np.linalg.cholesky(C_psd)
        except np.linalg.LinAlgError:
            C_psd = C_psd + np.eye(m) * 1e-4
            diag_sqrt = np.sqrt(np.diag(C_psd))
            C_psd = C_psd / np.outer(diag_sqrt, diag_sqrt)
            L = np.linalg.cholesky(C_psd)

        blocks.append((idxs, L))

    return blocks


def sample_correlated_multipliers(n_players, randomness_pct, cholesky_blocks):
    """Draw correlated (or independent if blocks is None) projection multipliers."""
    sigma = (float(randomness_pct) / 100.0) / np.sqrt(3.0)
    if cholesky_blocks is None:
        z = np.random.standard_normal(n_players)
    else:
        z = np.zeros(n_players, dtype=float)
        for idxs, L in cholesky_blocks:
            z[idxs] = L @ np.random.standard_normal(len(idxs))

    raw_mult = 1.0 + z * sigma
    lower = max(0.05, 1.0 - 2.5 * sigma)
    upper = 1.0 + 2.5 * sigma
    return np.clip(raw_mult, lower, upper)


# ==============================================================================
# 3. OPTIMIZATION ENGINE
# ==============================================================================

def run_optimization(
    player_df, num_lineups, min_salary, randomness_pct, correlation_pct,
    global_max_pct, min_low_own_players, low_own_threshold, ownership_column_name,
    min_unique, exposure_settings, avoid_dst_vs_offense, exclusion_rules,
    flex_settings, opt_metric, custom_groups,
    effective_game_rules, effective_team_rules,
    cap_unstacked_sal, max_unstacked_pair_sal, primary_sal_floor, conditional_rules
):
    lineups = []
    df = player_df.copy()
    df = df[df['Exclude'] == False].reset_index(drop=True)
    locked_players = df[df['Lock'] == True].index.tolist()
    player_ids = df.index.tolist()
    id_to_idx = {str(df.loc[i, 'ID']): i for i in player_ids}

    status_text = st.empty()
    bar = st.progress(0)

    # Precompute per-game Cholesky correlation blocks once per optimization run
    cholesky_blocks = build_game_cholesky_blocks(df, correlation_pct) if randomness_pct > 0 else None

    # Precompute team-level index maps for stacking, bring-backs, primary receivers, and unstacked caps
    team_meta = {}
    for team in df['Team'].unique():
        tm_df = df[df['Team'] == team]
        opp_vals = [o for o in tm_df['Opp'].unique() if o and o != team]
        opp_team = opp_vals[0] if opp_vals else ''

        qb_idxs = tm_df[tm_df['Position'] == 'QB'].index.tolist()
        wr_te_df = tm_df[tm_df['Position'].isin(['WR', 'TE'])].sort_values(['Projection', 'Salary'], ascending=[False, False])
        wr_te_idxs = wr_te_df.index.tolist()

        rb_df = tm_df[tm_df['Position'] == 'RB'].sort_values(['Projection', 'Salary'], ascending=[False, False])
        rb_idxs = rb_df.index.tolist()
        rb1_idxs = rb_idxs[:1]

        # Primary pass catchers: Top 2 WR/TE by projection OR salary >= primary_sal_floor
        top2_wr_te = set(wr_te_idxs[:2])
        high_sal_wr_te = set(wr_te_df[wr_te_df['Salary'] >= primary_sal_floor].index.tolist())
        primary_wr_te_idxs = sorted(top2_wr_te | high_sal_wr_te)

        opp_wr_te_idxs = df[(df['Team'] == opp_team) & (df['Position'].isin(['WR', 'TE']))].index.tolist() if opp_team else []
        opp_skill_idxs = df[(df['Team'] == opp_team) & (df['Position'].isin(['WR', 'TE', 'RB']))].index.tolist() if opp_team else []

        team_meta[team] = {
            'opp': opp_team,
            'qb_idxs': qb_idxs,
            'wr_te_idxs': wr_te_idxs,
            'rb_idxs': rb_idxs,
            'rb1_idxs': rb1_idxs,
            'primary_wr_te_idxs': primary_wr_te_idxs,
            'opp_wr_te_idxs': opp_wr_te_idxs,
            'opp_skill_idxs': opp_skill_idxs,
        }

    # Precompute per-game index maps for game limits
    game_meta = []
    for g_key, g_rule in effective_game_rules.items():
        g_teams = g_rule['teams']
        off_idxs = df[(df['Team'].isin(g_teams)) & (df['Position'].isin(['QB', 'RB', 'WR', 'TE']))].index.tolist()
        rb_idxs = df[(df['Team'].isin(g_teams)) & (df['Position'] == 'RB')].index.tolist()
        game_meta.append({
            'game': g_key,
            'min_off': int(g_rule['Min Off']),
            'max_off': int(g_rule['Max Off']),
            'max_rb': int(g_rule['Max RB']),
            'off_idxs': off_idxs,
            'rb_idxs': rb_idxs,
        })

    # Precompute DST vs opposing offense map
    dst_opp_map = {}
    if avoid_dst_vs_offense:
        for team, meta in team_meta.items():
            opp_team = meta['opp']
            if opp_team:
                opp_off_idxs = df[(df['Team'] == opp_team) & (df['Position'].isin(['QB', 'RB', 'WR', 'TE']))].index.tolist()
                dst_idx_list = df[(df['Team'] == team) & (df['Position'] == 'DST')].index.tolist()
                if dst_idx_list and opp_off_idxs:
                    dst_opp_map[dst_idx_list[0]] = opp_off_idxs

    # Precompute legacy sidebar exclusion rules
    active_rules = []
    for trigger_id, exclude_ids in exclusion_rules:
        if str(trigger_id) in id_to_idx:
            trigger_idx = id_to_idx[str(trigger_id)]
            exclude_indices = [id_to_idx[str(exc_id)] for exc_id in exclude_ids if str(exc_id) in id_to_idx]
            if exclude_indices:
                active_rules.append((trigger_idx, exclude_indices))

    # Precompute game-scoped conditional rules
    active_cond_rules = []
    for rule in conditional_rules:
        trig_idxs = [id_to_idx[str(pid)] for pid in rule.get('triggers', []) if str(pid) in id_to_idx]
        targ_idxs = [id_to_idx[str(pid)] for pid in rule.get('targets', []) if str(pid) in id_to_idx]
        if not targ_idxs:
            continue
        r_type = rule['type']
        n_val = int(rule['n'])
        if r_type.startswith("IF ANY") and not trig_idxs:
            continue
        active_cond_rules.append({
            'type': r_type,
            'trig_idxs': trig_idxs,
            'targ_idxs': targ_idxs,
            'n': n_val,
        })

    # Precompute custom exposure groups
    active_groups = []
    for g_idx, grp in enumerate(custom_groups):
        grp_indices = [id_to_idx[str(pid)] for pid in grp['player_ids'] if str(pid) in id_to_idx]
        if len(grp_indices) == len(grp['player_ids']):
            active_groups.append({
                'id': g_idx,
                'name': grp['name'],
                'indices': grp_indices,
                'min_count': int(np.ceil((grp['min_pct'] / 100.0) * num_lineups)),
                'max_count': int(np.floor((grp['max_pct'] / 100.0) * num_lineups)),
                'size': len(grp_indices)
            })

    flex_counts = {'RB': 0, 'WR': 0, 'TE': 0}
    st.session_state.group_counts = {g['name']: 0 for g in active_groups}

    for k in range(num_lineups):
        status_text.text(f"Generating Lineup {k+1} of {num_lineups}...")
        bar.progress((k + 1) / num_lineups)

        if randomness_pct > 0:
            current_noise = sample_correlated_multipliers(len(df), randomness_pct, cholesky_blocks)
            df['Optimization_Proj'] = df[opt_metric].values * current_noise
        else:
            df['Optimization_Proj'] = df[opt_metric]

        for i in player_ids:
            pid = df.loc[i, 'ID']
            min_exp_pct = df.loc[i, 'Min Exposure (%)']
            if min_exp_pct > 0:
                target_count = int(np.ceil((min_exp_pct / 100.0) * num_lineups))
                if st.session_state.exposure_counts.get(pid, 0) < target_count:
                    df.loc[i, 'Optimization_Proj'] += 1000

        # Boost group members if the group still needs to hit its minimum exposure
        for grp in active_groups:
            needed = grp['min_count'] - st.session_state.group_counts.get(grp['name'], 0)
            if needed > 0:
                for idx in grp['indices']:
                    df.loc[idx, 'Optimization_Proj'] += 1000

        # Cloud-safe solver parameters
        prob = lp.LpProblem(f"NFL_Lineup_{k}", sense=-1)
        player_vars = lp.LpVariable.dicts("Player", player_ids, 0, 1, "Binary")

        prob += lp.lpSum([df.loc[i, 'Optimization_Proj'] * player_vars[i] for i in player_ids])
        prob += lp.lpSum([df.loc[i, 'Salary'] * player_vars[i] for i in player_ids]) <= SALARY_CAP
        prob += lp.lpSum([df.loc[i, 'Salary'] * player_vars[i] for i in player_ids]) >= min_salary
        prob += lp.lpSum([player_vars[i] for i in player_ids]) == ROSTER_SIZE

        for pos, (min_p, max_p) in POSITIONS.items():
            current_max_p = max_p
            if pos in ['RB', 'WR', 'TE']:
                allowed_count = int(np.ceil((flex_settings[pos] / 100.0) * num_lineups))
                if flex_counts[pos] >= allowed_count:
                    current_max_p = min_p
            pos_vars = [player_vars[i] for i in player_ids if df.loc[i, 'Position'] == pos]
            prob += lp.lpSum(pos_vars) >= min_p
            prob += lp.lpSum(pos_vars) <= current_max_p

        prob += lp.lpSum([player_vars[i] for i in player_ids if df.loc[i, 'Position'] in ['RB', 'WR', 'TE']]) == 7

        for i in locked_players:
            prob += player_vars[i] == 1

        # --- PER-GAME LIMITS (Min/Max Offensive Players & Max RBs per Game) ---
        for gm in game_meta:
            if gm['min_off'] > 0 and gm['off_idxs']:
                prob += lp.lpSum([player_vars[i] for i in gm['off_idxs']]) >= gm['min_off']
            if gm['max_off'] < ROSTER_SIZE and gm['off_idxs']:
                prob += lp.lpSum([player_vars[i] for i in gm['off_idxs']]) <= gm['max_off']
            if gm['max_rb'] < 3 and gm['rb_idxs']:
                prob += lp.lpSum([player_vars[i] for i in gm['rb_idxs']]) <= gm['max_rb']

        # --- PER-TEAM / QB STACKING, PRIMARY FILTER, BRING-BACK & UNSTACKED CAP ---
        for team, meta in team_meta.items():
            t_rule = effective_team_rules.get(team)
            if not t_rule:
                continue

            qb_idxs = meta['qb_idxs']
            wr_te_idxs = meta['wr_te_idxs']
            inc_rb = bool(t_rule['Inc RB'])
            stack_pool = wr_te_idxs + meta['rb_idxs'] if inc_rb else wr_te_idxs

            t_min_stk = int(t_rule['Min Stk'])
            t_max_stk = max(t_min_stk, int(t_rule['Max Stk']))
            t_prim = bool(t_rule['Prim'])
            t_min_bb = int(t_rule['Min BB'])
            t_bb_rb = bool(t_rule['BB RB'])
            t_unstk = str(t_rule['Unstk'])

            # 1) QB Stacking (min/max + primary target requirement)
            if qb_idxs and stack_pool:
                for qb_i in qb_idxs:
                    if t_min_stk > 0:
                        prob += lp.lpSum([player_vars[r] for r in stack_pool]) - t_min_stk * player_vars[qb_i] >= 0
                    if t_max_stk < ROSTER_SIZE:
                        prob += lp.lpSum([player_vars[r] for r in stack_pool]) <= t_max_stk + ROSTER_SIZE * (1 - player_vars[qb_i])
                    if t_prim and t_min_stk >= 1:
                        prim_pool = meta['primary_wr_te_idxs'] + (meta['rb1_idxs'] if inc_rb else [])
                        if prim_pool:
                            prob += lp.lpSum([player_vars[r] for r in prim_pool]) - player_vars[qb_i] >= 0

            # 2) QB Stack Bring-Back
            if qb_idxs and t_min_bb > 0:
                bb_pool = meta['opp_skill_idxs'] if t_bb_rb else meta['opp_wr_te_idxs']
                if bb_pool:
                    for qb_i in qb_idxs:
                        prob += lp.lpSum([player_vars[p] for p in bb_pool]) - t_min_bb * player_vars[qb_i] >= 0

            # 3) Unstacked WR/TE Cap (Global Salary-Aware or Per-Team Override)
            if len(wr_te_idxs) >= 2:
                qb_sum = lp.lpSum([player_vars[q] for q in qb_idxs]) if qb_idxs else 0
                if t_unstk == "Max 1":
                    prob += lp.lpSum([player_vars[r] for r in wr_te_idxs]) <= 1 + 4 * qb_sum
                elif t_unstk == "Max 2":
                    prob += lp.lpSum([player_vars[r] for r in wr_te_idxs]) <= 2 + 4 * qb_sum
                elif t_unstk == "Global" and cap_unstacked_sal:
                    n_rec = len(wr_te_idxs)
                    for a in range(n_rec):
                        ia = wr_te_idxs[a]
                        sal_a = df.loc[ia, 'Salary']
                        for b in range(a + 1, n_rec):
                            ib = wr_te_idxs[b]
                            if sal_a + df.loc[ib, 'Salary'] > max_unstacked_pair_sal:
                                prob += player_vars[ia] + player_vars[ib] <= 1 + qb_sum
                    if n_rec >= 3:
                        prob += lp.lpSum([player_vars[r] for r in wr_te_idxs]) <= 2 + 4 * qb_sum

        # --- GAME-SCOPED CONDITIONAL RULES ---
        for cr in active_cond_rules:
            r_type = cr['type']
            trig_idxs = cr['trig_idxs']
            targ_idxs = cr['targ_idxs']
            n_val = cr['n']
            targ_sum = lp.lpSum([player_vars[i] for i in targ_idxs])

            if r_type == COND_RULE_TYPES[0]:  # IF ANY -> AT LEAST N
                for t_idx in trig_idxs:
                    prob += targ_sum >= n_val * player_vars[t_idx]
            elif r_type == COND_RULE_TYPES[1]:  # IF ANY -> AT MOST N
                for t_idx in trig_idxs:
                    prob += targ_sum <= n_val + len(targ_idxs) * (1 - player_vars[t_idx])
            elif r_type == COND_RULE_TYPES[2]:  # AT MOST N UNLESS EXCEPTIONS
                exc_sum = lp.lpSum([player_vars[e] for e in trig_idxs]) if trig_idxs else 0
                prob += targ_sum <= n_val + len(targ_idxs) * exc_sum
            elif r_type == COND_RULE_TYPES[3]:  # AT MOST N
                prob += targ_sum <= n_val
            elif r_type == COND_RULE_TYPES[4]:  # AT LEAST N
                prob += targ_sum >= n_val

        if min_low_own_players > 0:
            low_own_idxs = df[df[ownership_column_name] < low_own_threshold].index
            prob += lp.lpSum([player_vars[i] for i in low_own_idxs]) >= min_low_own_players

        if len(lineups) > 0 and min_unique > 0:
            for prev_lineup in lineups:
                prob += lp.lpSum([player_vars[pid] for pid in prev_lineup['ID_List']]) <= (ROSTER_SIZE - min_unique)

        if avoid_dst_vs_offense:
            for dst_idx, opp_off_idxs in dst_opp_map.items():
                prob += lp.lpSum([player_vars[o] for o in opp_off_idxs]) + 9 * player_vars[dst_idx] <= 9

        for trig_idx, excl_indices in active_rules:
            for exc_idx in excl_indices:
                prob += player_vars[trig_idx] + player_vars[exc_idx] <= 1

        for grp in active_groups:
            g_name = grp['name']
            curr_g_count = st.session_state.group_counts.get(g_name, 0)
            remaining_lineups = num_lineups - k

            if curr_g_count >= grp['max_count']:
                prob += lp.lpSum([player_vars[idx] for idx in grp['indices']]) <= (grp['size'] - 1)

            needed = grp['min_count'] - curr_g_count
            if needed > 0 and needed >= remaining_lineups:
                can_force = True
                for idx in grp['indices']:
                    pid = df.loc[idx, 'ID']
                    player_max = df.loc[idx, 'Max Exposure (%)']
                    player_min = df.loc[idx, 'Min Exposure (%)']

                    if player_max != 100:
                        eff_max = player_max / 100.0
                    else:
                        base_max = min(global_max_pct, exposure_settings.get(df.loc[idx, 'Position'], 100))
                        eff_max = max(base_max, player_min) / 100.0

                    if st.session_state.exposure_counts.get(pid, 0) >= int(np.ceil(eff_max * num_lineups)):
                        can_force = False
                        break

                if can_force:
                    prob += lp.lpSum([player_vars[idx] for idx in grp['indices']]) == grp['size']

        for i in player_ids:
            pid = df.loc[i, 'ID']
            player_max = df.loc[i, 'Max Exposure (%)']
            player_min = df.loc[i, 'Min Exposure (%)']

            if player_max != 100:
                effective_max_pct = player_max / 100.0
            else:
                base_max = min(global_max_pct, exposure_settings.get(df.loc[i, 'Position'], 100))
                effective_max_pct = max(base_max, player_min) / 100.0

            if st.session_state.exposure_counts.get(pid, 0) >= int(np.ceil(effective_max_pct * num_lineups)):
                prob += player_vars[i] == 0

        prob.solve(lp.PULP_CBC_CMD(msg=0))

        if prob.status == 1:
            current_ids = [i for i in player_ids if player_vars[i].varValue == 1.0]

            n_rb = len([i for i in current_ids if df.loc[i, 'Position'] == 'RB'])
            n_wr = len([i for i in current_ids if df.loc[i, 'Position'] == 'WR'])
            n_te = len([i for i in current_ids if df.loc[i, 'Position'] == 'TE'])

            if n_rb > 2:
                flex_counts['RB'] += 1
            elif n_wr > 3:
                flex_counts['WR'] += 1
            elif n_te > 1:
                flex_counts['TE'] += 1

            for i in current_ids:
                pid = df.loc[i, 'ID']
                st.session_state.exposure_counts[pid] = st.session_state.exposure_counts.get(pid, 0) + 1

            for grp in active_groups:
                if all(idx in current_ids for idx in grp['indices']):
                    st.session_state.group_counts[grp['name']] = st.session_state.group_counts.get(grp['name'], 0) + 1

            sorted_df = get_sorted_lineup_df(df, current_ids)

            lineups.append({
                'Lineup Num': k + 1,
                'Total Points': round(df.loc[current_ids, opt_metric].sum(), 2),
                'Salary': df.loc[current_ids, 'Salary'].sum(),
                'ID_List': current_ids,
                'Lineup_DF': sorted_df,
                'DK_Upload_Row': format_dk_csv_lineup(sorted_df)
            })
        else:
            pos_counts = df['Position'].value_counts().to_dict()
            max_sal = df['Salary'].max()
            st.error(
                f"Solver failed for Lineup {k+1} | Status: {lp.LpStatus[prob.status]} | "
                f"Positions in pool: {pos_counts} | Max Player Salary: ${max_sal:,.0f} | "
                f"Active Conditional Rules: {len(active_cond_rules)}"
            )
            break

    bar.empty()
    status_text.text("Optimization Complete!")
    return pd.DataFrame(lineups)


# ==============================================================================
# 4. MAIN APP UI
# ==============================================================================

st.title("🏈 Pro NFL DFS Optimizer")
st.markdown("Build tournament-winning lineups with **Correlated Variance**, **Game-by-Game Rules**, and **Exposure Control**.")

with st.sidebar:
    st.header("⚙️ Generator Settings")
    num_lineups = st.number_input("Number of Lineups", 1, 150, 5)
    opt_metric = st.selectbox("Optimize Based On", ["Projection", "Ceiling", "Floor", "Value"], help="Select the stat the optimizer will maximize.")

    with st.expander("📊 Exposure Controls", expanded=False):
        st.markdown("**Global Max Exposure Limits**")
        global_max_pct = st.slider("Global Cap (All Players)", 0, 100, 100)
        st.markdown("---")
        st.markdown("**Position Caps (Overrides Global if Lower)**")
        exp_qb = st.number_input("Max QB %", 0, 100, 100)
        exp_rb = st.number_input("Max RB %", 0, 100, 100)
        exp_wr = st.number_input("Max WR %", 0, 100, 100)
        exp_te = st.number_input("Max TE %", 0, 100, 100)
        exp_dst = st.number_input("Max DST %", 0, 100, 100)
        exposure_settings = {'QB': exp_qb, 'RB': exp_rb, 'WR': exp_wr, 'TE': exp_te, 'DST': exp_dst}

    min_unique = st.slider("Min Unique Players per Lineup", 0, 9, 1)

    st.divider()
    st.header("🧠 Global Strategy Defaults")
    st.caption("Seeds all teams automatically. Override individual games/QBs in the **Game & QB Rules** tab.")

    stack_qb = st.checkbox("Stack QB with WR/TE", value=True)
    if stack_qb:
        c1, c2 = st.columns(2)
        min_pc = c1.number_input("Min Stack", 1, 3, 1)
        max_pc = c2.number_input("Max Stack", 1, 4, 2)
        if max_pc < min_pc:
            max_pc = min_pc
        global_primary_req = st.checkbox(
            "Require Primary Receiver", value=True,
            help="At least 1 stacked receiver must be a team's Top 2 WR/TE by projection or >= Primary Salary Floor."
        )
        primary_sal_floor = st.number_input("Primary Salary Floor ($)", 3000, 8000, 4500, step=500)
    else:
        min_pc, max_pc = 0, 4
        global_primary_req = False
        primary_sal_floor = 4500

    c_bb1, c_bb2 = st.columns([1.2, 1.3])
    global_min_bb = c_bb1.number_input("Min Bring-Back", 0, 2, 0, help="Opposing players required when rostering a QB.")
    global_bb_inc_rb = c_bb2.checkbox("Allow RB BB", value=False, help="Allow opposing RBs to satisfy Bring-Back.")

    cap_unstacked_sal = st.checkbox(
        "Cap Unstacked WR/TE by Salary", value=True,
        help="Blocks pairing 2+ WR/TEs from the same team without their QB if combined salary exceeds threshold."
    )
    if cap_unstacked_sal:
        max_unstacked_pair_sal = st.number_input("Max Unstacked Pair Sal ($)", 6000, 18000, 9500, step=500)
    else:
        max_unstacked_pair_sal = 999999

    avoid_dst_vs_offense = st.checkbox("Avoid DST vs Opposing Offense", value=True)

    with st.expander("Flex Position Allocation", expanded=False):
        st.write("Limit how often each position appears in the FLEX spot.")
        flex_rb_pct = st.slider("Max Flex RB %", 0, 100, 100)
        flex_wr_pct = st.slider("Max Flex WR %", 0, 100, 100)
        flex_te_pct = st.slider("Max Flex TE %", 0, 100, 100)
        flex_settings = {'RB': flex_rb_pct, 'WR': flex_wr_pct, 'TE': flex_te_pct}

    min_salary = st.number_input("Min Lineup Salary", 45000, 50000, 49000, step=100)
    st.divider()

    st.header("📢 Ownership")
    own_col = 'Small_Field_Own' if st.radio("Ownership Source", ['Small Field', 'Large Field']) == 'Small Field' else 'Large_Field_Own'
    c1, c2 = st.columns(2)
    min_low_own_players = c1.number_input("Min Low-Owned Players", 0, 9, 0)
    low_own_threshold = c2.number_input("Low Own Threshold (%)", 0.0, 100.0, 10.0)

    st.divider()
    st.header("🎲 Randomness & Correlation")
    randomness = st.slider(
        "Projection Randomness (%)", 0, 50, 0,
        help="Adds volatility across lineups. Recommended 15–25% for GPPs with correlation active."
    )
    correlation_pct = st.slider(
        "Correlation Strength (%)", 0, 100, 100,
        help="0% = independent noise per player. 100% = full empirical NFL game/team correlations."
    )
    if randomness == 0 and correlation_pct > 0:
        st.caption("ℹ️ Set Projection Randomness > 0% to activate correlated game variance.")

# --- FILE UPLOAD & DEFAULT LOAD LOGIC ---
uploaded_file = st.file_uploader("Upload Player CSV (Optional)", type=['csv'])
DEFAULT_FILE_PATH = "default_projections.csv"

data_source = uploaded_file if uploaded_file else (DEFAULT_FILE_PATH if os.path.exists(DEFAULT_FILE_PATH) else None)

if data_source:
    source_name = uploaded_file.name if uploaded_file else "default"

    if st.session_state.player_data is None or st.session_state.get('uploaded_file_name') != source_name:
        st.session_state.player_data = load_and_clean_data(data_source)
        st.session_state.results_df = None
        st.session_state.game_rule_overrides = {}
        st.session_state.team_rule_overrides = {}
        st.session_state.conditional_rules = []
        if st.session_state.player_data is not None:
            st.session_state.uploaded_file_name = source_name

if st.session_state.player_data is None:
    st.info("Please upload a CSV file or ensure 'default_projections.csv' is in the project folder.")

else:
    # Ensure projection boost columns exist (safe across in-session hot reloads)
    for base_col, src_col in [
        ('Base_Projection', 'Projection'),
        ('Base_Floor', 'Floor'),
        ('Base_Ceiling', 'Ceiling'),
        ('Base_Value', 'Value'),
    ]:
        if base_col not in st.session_state.player_data.columns:
            st.session_state.player_data[base_col] = st.session_state.player_data[src_col].copy()
    if 'Boost (%)' not in st.session_state.player_data.columns:
        st.session_state.player_data['Boost (%)'] = 0

    df_all = st.session_state.player_data
    ordered_games, matchups, team_to_game, team_to_opp = build_slate_matchups(df_all)

    # Player label dictionary for selectors
    df_display = df_all.copy()
    df_display['Label'] = df_display['Name'] + " (" + df_display['Position'] + " · " + df_display['Team'] + ") $" + df_display['Salary'].astype(int).astype(str)
    player_options = dict(zip(df_display['ID'], df_display['Label']))
    player_short_name = dict(zip(df_display['ID'], df_display['Name']))

    # --- SIDEBAR: CUSTOM GROUPS & LEGACY EXCLUSIONS ---
    st.sidebar.divider()
    st.sidebar.header("🧩 Custom Groups & Cores")
    with st.sidebar.expander("Add Custom Stack / Group", expanded=False):
        with st.form("group_form"):
            grp_name = st.text_input("Group Name", value=f"Stack {chr(65 + len(st.session_state.custom_groups))}")
            grp_players = st.multiselect("Select Group Players", options=player_options.keys(), format_func=lambda x: player_options[x])
            col_gmin, col_gmax = st.columns(2)
            min_grp_exp = col_gmin.number_input("Min Exposure %", 0, 100, 0, step=5)
            max_grp_exp = col_gmax.number_input("Max Exposure %", 0, 100, 100, step=5)

            submitted_grp = st.form_submit_button("Add Group")
            if submitted_grp:
                if len(grp_players) < 2:
                    st.error("Please select at least 2 players.")
                elif min_grp_exp > max_grp_exp:
                    st.error("Min Exposure cannot exceed Max Exposure.")
                else:
                    st.session_state.custom_groups.append({
                        'name': grp_name,
                        'player_ids': grp_players,
                        'min_pct': min_grp_exp,
                        'max_pct': max_grp_exp
                    })
                    st.success(f"Added {grp_name}!")
                    st.rerun()

        if st.session_state.custom_groups:
            st.markdown("**Active Stacks & Cores:**")
            for idx, grp in enumerate(st.session_state.custom_groups):
                p_names = ", ".join([player_short_name.get(pid, pid) for pid in grp['player_ids']])
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.caption(f"**{grp['name']}** ({grp['min_pct']}% - {grp['max_pct']}%)")
                    st.text(f"{p_names}")
                with c2:
                    if st.button("❌", key=f"del_grp_{idx}"):
                        st.session_state.custom_groups.pop(idx)
                        st.rerun()

            if st.button("Clear All Groups"):
                st.session_state.custom_groups = []
                st.rerun()

    st.sidebar.divider()
    st.sidebar.header("🚫 Quick Player Exclusions")
    with st.sidebar.expander("Add Exclusion Rules", expanded=False):
        with st.form("exclusion_form"):
            st.caption("If 'Trigger Player' is selected, exclude all 'Excluded Players'.")
            trigger = st.selectbox("Trigger Player", options=player_options.keys(), format_func=lambda x: player_options[x])
            excludes = st.multiselect("Excluded Players", options=player_options.keys(), format_func=lambda x: player_options[x])

            submitted = st.form_submit_button("Add Rule")
            if submitted and excludes:
                st.session_state.exclusion_rules.append((trigger, excludes))
                st.success("Rule Added!")

        if st.session_state.exclusion_rules:
            st.markdown("**Active Rules:**")
            for idx, (trig, excls) in enumerate(st.session_state.exclusion_rules):
                trig_name = player_short_name.get(trig, trig)
                excl_names = ", ".join([player_short_name.get(e, e) for e in excls])
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.text(f"If {trig_name} -> No {excl_names}")
                with col2:
                    if st.button("❌", key=f"del_{idx}"):
                        st.session_state.exclusion_rules.pop(idx)
                        st.rerun()

            if st.button("Clear All Rules"):
                st.session_state.exclusion_rules = []
                st.rerun()

    # ==========================================================================
    # BUILD EFFECTIVE GAME & TEAM RULE TABLES (MERGING DEFAULTS + OVERRIDES)
    # ==========================================================================
    effective_game_rules = {}
    game_rows = []
    for g_key in ordered_games:
        ov = st.session_state.game_rule_overrides.get(g_key, {})
        row_data = {
            'Game': g_key,
            'Min Off': int(ov.get('Min Off', 0)),
            'Max Off': int(ov.get('Max Off', ROSTER_SIZE)),
            'Max RB': int(ov.get('Max RB', 3)),
            'teams': matchups[g_key],
        }
        effective_game_rules[g_key] = row_data
        game_rows.append({k: row_data[k] for k in ['Game', 'Min Off', 'Max Off', 'Max RB']})
    game_rules_df = pd.DataFrame(game_rows)

    effective_team_rules = {}
    team_rows = []
    ordered_teams = []
    for g_key in ordered_games:
        for tm in matchups[g_key]:
            if tm not in ordered_teams:
                ordered_teams.append(tm)

    for tm in ordered_teams:
        tm_qbs = df_all[(df_all['Team'] == tm) & (df_all['Position'] == 'QB')].sort_values(['Projection', 'Salary'], ascending=[False, False])
        qb_label = tm_qbs.iloc[0]['Name'] if not tm_qbs.empty else "—"
        ov = st.session_state.team_rule_overrides.get(tm, {})
        row_data = {
            'Game': team_to_game.get(tm, tm),
            'Tm': tm,
            'QB': qb_label,
            'Min Stk': int(ov.get('Min Stk', min_pc if stack_qb else 0)),
            'Max Stk': int(ov.get('Max Stk', max_pc)),
            'Inc RB': bool(ov.get('Inc RB', False)),
            'Prim': bool(ov.get('Prim', global_primary_req)),
            'Min BB': int(ov.get('Min BB', global_min_bb)),
            'BB RB': bool(ov.get('BB RB', global_bb_inc_rb)),
            'Unstk': str(ov.get('Unstk', "Global")),
        }
        effective_team_rules[tm] = row_data
        team_rows.append(row_data)
    team_rules_df = pd.DataFrame(team_rows)

    n_game_ov = len(st.session_state.game_rule_overrides)
    n_team_ov = len(st.session_state.team_rule_overrides)
    n_cond = len(st.session_state.conditional_rules)

    game_tab_label = f"🏟️ Game & QB Rules ({n_game_ov + n_team_ov})" if (n_game_ov + n_team_ov) > 0 else "🏟️ Game & QB Rules"
    cond_tab_label = f"🎯 Conditional Rules ({n_cond})" if n_cond > 0 else "🎯 Conditional Rules"

    tab_pool, tab_games, tab_cond = st.tabs(["📋 Player Pool", game_tab_label, cond_tab_label])

    # ==========================================================================
    # TAB 1: PLAYER POOL & CONSTRAINTS (NO-SCROLL, INSTANT SYNC)
    # ==========================================================================
    with tab_pool:
        f1, f2, f3 = st.columns([2.2, 1.5, 1.3])
        with f1:
            pos_filter = st.segmented_control(
                "Position", ["All", "QB", "RB", "WR", "TE", "DST"],
                default="All", selection_mode="single", label_visibility="collapsed"
            )
        with f2:
            search_query = st.text_input("Search", placeholder="🔍 Search player...", label_visibility="collapsed")
        with f3:
            teams = sorted(df_all['Team'].dropna().unique().tolist())
            team_filter = st.multiselect("Team", teams, placeholder="All Teams", label_visibility="collapsed")

        t1, t2, t3 = st.columns([1.1, 1.4, 2.5])
        with t1:
            modified_only = st.checkbox("Modified only", value=False, help="Show only locked, excluded, boosted/lowered, or custom-exposure players")
        with t2:
            show_extra_stats = st.checkbox("Show Base / Flr / Ceil / Val", value=False)
        with t3:
            n_locks = int(df_all['Lock'].sum())
            n_excls = int(df_all['Exclude'].sum())
            n_custom = int(((df_all['Min Exposure (%)'] > 0) | (df_all['Max Exposure (%)'] < 100)).sum())
            n_boosted = int(((df_all['Boost (%)'] != 0) | ((df_all['Projection'] - df_all['Base_Projection']).abs() > 0.01)).sum())
            st.caption(f"Active: **{n_locks}** Locked · **{n_excls}** Excl · **{n_custom}** Exp · **{n_boosted}** Adj Proj")

        with st.expander("⚡ Quick Boost / Lower Projections (Players or Team)", expanded=False):
            qb_mode = st.radio("Target", ["Specific Players", "Team Unit"], horizontal=True, label_visibility="collapsed", key="quick_boost_mode")
            if qb_mode == "Specific Players":
                bc1, bc2, bc3, bc4 = st.columns([2.8, 1.0, 0.9, 0.9])
                sel_boost_pids = bc1.multiselect(
                    "Players", options=player_options.keys(), format_func=lambda x: player_options[x],
                    placeholder="Select players to boost or lower...", label_visibility="collapsed", key="quick_boost_pids"
                )
                boost_val = bc2.number_input("Adj %", min_value=-90, max_value=200, value=10, step=5, label_visibility="collapsed", key="quick_boost_val")
                if bc3.button("Apply %", use_container_width=True, key="apply_player_boost_btn"):
                    if sel_boost_pids:
                        target_idxs = st.session_state.player_data.index[st.session_state.player_data['ID'].isin(sel_boost_pids)].tolist()
                        for idx in target_idxs:
                            apply_projection_boost(st.session_state.player_data, idx, boost_val)
                        st.rerun()
                if bc4.button("↺ Reset Proj", use_container_width=True, key="reset_proj_only_btn1"):
                    reset_all_projections(st.session_state.player_data)
                    st.rerun()
            else:
                bc1, bc2, bc3, bc4, bc5 = st.columns([1.2, 1.6, 1.0, 0.9, 0.9])
                sel_boost_tm = bc1.selectbox("Team", teams, label_visibility="collapsed", key="quick_boost_tm")
                sel_boost_unit = bc2.selectbox(
                    "Unit", ["All Offense", "Passing (QB/WR/TE)", "WR / TE", "RB", "QB", "DST"],
                    label_visibility="collapsed", key="quick_boost_unit"
                )
                boost_val = bc3.number_input("Adj %", min_value=-90, max_value=200, value=10, step=5, label_visibility="collapsed", key="quick_boost_tm_val")
                unit_pos_map = {
                    "All Offense": ['QB', 'RB', 'WR', 'TE'],
                    "Passing (QB/WR/TE)": ['QB', 'WR', 'TE'],
                    "WR / TE": ['WR', 'TE'],
                    "RB": ['RB'],
                    "QB": ['QB'],
                    "DST": ['DST'],
                }
                if bc4.button("Apply %", use_container_width=True, key="apply_team_boost_btn"):
                    target_idxs = st.session_state.player_data.index[
                        (st.session_state.player_data['Team'] == sel_boost_tm) &
                        (st.session_state.player_data['Position'].isin(unit_pos_map[sel_boost_unit]))
                    ].tolist()
                    for idx in target_idxs:
                        apply_projection_boost(st.session_state.player_data, idx, boost_val)
                    st.rerun()
                if bc5.button("↺ Reset Proj", use_container_width=True, key="reset_proj_only_btn2"):
                    reset_all_projections(st.session_state.player_data)
                    st.rerun()

        mask = pd.Series(True, index=df_all.index)
        if pos_filter and pos_filter != "All":
            mask &= (df_all['Position'] == pos_filter)
        if search_query:
            mask &= df_all['Name'].str.contains(search_query, case=False, na=False)
        if team_filter:
            mask &= df_all['Team'].isin(team_filter)
        if modified_only:
            mask &= (
                (df_all['Lock'] == True) |
                (df_all['Exclude'] == True) |
                (df_all['Min Exposure (%)'] > 0) |
                (df_all['Max Exposure (%)'] < 100) |
                (df_all['Boost (%)'] != 0) |
                ((df_all['Projection'] - df_all['Base_Projection']).abs() > 0.01)
            )

        filtered_pool = df_all.loc[mask]

        cfg = {
            "Lock": st.column_config.CheckboxColumn("🔒", width=40),
            "Exclude": st.column_config.CheckboxColumn("🚫", width=40),
            "Name": st.column_config.TextColumn("Player", width="medium"),
            "Position": st.column_config.TextColumn("Pos", width=45),
            "Team": st.column_config.TextColumn("Tm", width=50),
            "Salary": st.column_config.NumberColumn("Sal", format="$%d", width=65, disabled=True),
            "Base_Projection": st.column_config.NumberColumn("Base", format="%.1f", width=55, disabled=True),
            "Projection": st.column_config.NumberColumn("Proj", format="%.1f", width=60, help="Edit directly or use Adj% to scale from CSV baseline"),
            "Boost (%)": st.column_config.NumberColumn("Adj%", format="%+d%%", min_value=-90, max_value=200, step=5, width=60, help="Boost (+) or lower (-) projection % from CSV baseline"),
            "Ceiling": st.column_config.NumberColumn("Ceil", format="%.1f", width=60),
            "Floor": st.column_config.NumberColumn("Flr", format="%.1f", width=60),
            "Value": st.column_config.NumberColumn("Val", format="%.2f", width=55),
            "Min Exposure (%)": st.column_config.NumberColumn("Min%", format="%d%%", min_value=0, max_value=100, width=60),
            "Max Exposure (%)": st.column_config.NumberColumn("Max%", format="%d%%", min_value=0, max_value=100, width=60),
            "Small_Field_Own": st.column_config.NumberColumn("Own%", format="%.1f%%", width=60),
            "Large_Field_Own": st.column_config.NumberColumn("Own%", format="%.1f%%", width=60),
        }

        base_cols = ['Lock', 'Exclude', 'Name', 'Position', 'Team', 'Salary', 'Projection', 'Boost (%)', own_col, 'Min Exposure (%)', 'Max Exposure (%)']
        if show_extra_stats:
            base_cols = ['Lock', 'Exclude', 'Name', 'Position', 'Team', 'Salary', 'Base_Projection', 'Projection', 'Boost (%)', 'Floor', 'Ceiling', 'Value', own_col, 'Min Exposure (%)', 'Max Exposure (%)']
        display_cols = [col for col in base_cols if col in filtered_pool.columns]

        def sync_player_edits(visible_indices):
            edits = st.session_state.get("player_editor", {}).get("edited_rows", {})
            for row_pos, changes in edits.items():
                orig_idx = visible_indices[int(row_pos)]
                if "Boost (%)" in changes:
                    val = changes["Boost (%)"]
                    apply_projection_boost(st.session_state.player_data, orig_idx, 0 if pd.isna(val) else val)
                elif "Projection" in changes:
                    val = changes["Projection"]
                    new_p = st.session_state.player_data.at[orig_idx, 'Base_Projection'] if pd.isna(val) else val
                    apply_direct_projection(st.session_state.player_data, orig_idx, new_p)
                for col, val in changes.items():
                    if col in ("Boost (%)", "Projection"):
                        continue
                    if not pd.isna(val):
                        st.session_state.player_data.at[orig_idx, col] = val

        st.data_editor(
            filtered_pool[display_cols],
            column_config=cfg,
            disabled=["Name", "Position", "Team", "Salary", "Base_Projection", own_col],
            hide_index=True,
            use_container_width=True,
            height=420,
            key="player_editor",
            on_change=sync_player_edits,
            args=(filtered_pool.index.tolist(),)
        )

    # ==========================================================================
    # TAB 2: GAME-BY-GAME LIMITS & PER-TEAM / QB STACK MATRIX (INSTANT SYNC)
    # ==========================================================================
    with tab_games:
        g_head1, g_head2, g_head3 = st.columns([2.0, 1.8, 1.2])
        with g_head1:
            selected_game_filter = st.selectbox(
                "Filter Matchup", ["All Games"] + ordered_games,
                label_visibility="collapsed", key="game_matrix_filter"
            )
        with g_head2:
            st.caption(f"Overrides: **{n_game_ov}** Game · **{n_team_ov}** Team (auto-saved on edit)")
        with g_head3:
            if st.button("↺ Reset Overrides", use_container_width=True, key="reset_game_team_ov"):
                st.session_state.game_rule_overrides = {}
                st.session_state.team_rule_overrides = {}
                st.rerun()

        st.markdown("**Per-Team / QB Stack Matrix**")
        st.caption(
            "Customize rushing QBs (set `Min Stk = 0`, `Prim = ☐`), pass-catching RB stacks (`Inc RB = ☑`), "
            "bring-backs (`Min BB`), and unstacked WR/TE limits (`Unstk`) team by team."
        )

        visible_team_df = team_rules_df if selected_game_filter == "All Games" else team_rules_df[team_rules_df['Game'] == selected_game_filter]

        def sync_team_rules(visible_teams):
            edits = st.session_state.get("team_rules_editor", {}).get("edited_rows", {})
            for row_pos, changes in edits.items():
                tm = visible_teams[int(row_pos)]
                st.session_state.team_rule_overrides.setdefault(tm, {}).update(changes)

        st.data_editor(
            visible_team_df,
            column_config={
                "Game": st.column_config.TextColumn("Game", width=90),
                "Tm": st.column_config.TextColumn("Tm", width=45),
                "QB": st.column_config.TextColumn("Top QB", width="medium"),
                "Min Stk": st.column_config.NumberColumn("Min Stk", min_value=0, max_value=3, step=1, width=60, help="Min teammates with this QB (0 = allow naked QB)"),
                "Max Stk": st.column_config.NumberColumn("Max Stk", min_value=0, max_value=4, step=1, width=60, help="Max teammates with this QB"),
                "Inc RB": st.column_config.CheckboxColumn("Inc RB", width=55, help="Allow this team's RBs to count toward the QB stack"),
                "Prim": st.column_config.CheckboxColumn("Prim", width=50, help="Require at least 1 primary receiver (Top 2 WR/TE or >= Salary Floor)"),
                "Min BB": st.column_config.NumberColumn("Min BB", min_value=0, max_value=2, step=1, width=60, help="Min opposing bring-back players when QB is rostered"),
                "BB RB": st.column_config.CheckboxColumn("BB RB", width=55, help="Allow opposing RBs to satisfy Bring-Back"),
                "Unstk": st.column_config.SelectboxColumn("Unstk", options=["Global", "Max 1", "Max 2", "No Cap"], width=80, help="Unstacked WR/TE cap when QB is NOT rostered"),
            },
            disabled=["Game", "Tm", "QB"],
            hide_index=True,
            use_container_width=True,
            height=min(420, 42 + 35 * len(visible_team_df)),
            key="team_rules_editor",
            on_change=sync_team_rules,
            args=(visible_team_df['Tm'].tolist(),)
        )

        st.markdown("**Per-Game Exposure & Concentration Limits**")
        st.caption("Cap total offensive players (`QB/RB/WR/TE`) per game, force exposure to shootouts (`Min Off`), or prevent playing both RBs from the same game (`Max RB = 1`).")

        visible_game_df = game_rules_df if selected_game_filter == "All Games" else game_rules_df[game_rules_df['Game'] == selected_game_filter]

        def sync_game_rules(visible_games):
            edits = st.session_state.get("game_rules_editor", {}).get("edited_rows", {})
            for row_pos, changes in edits.items():
                gk = visible_games[int(row_pos)]
                st.session_state.game_rule_overrides.setdefault(gk, {}).update(changes)

        st.data_editor(
            visible_game_df,
            column_config={
                "Game": st.column_config.TextColumn("Matchup", width="medium"),
                "Min Off": st.column_config.NumberColumn("Min Off", min_value=0, max_value=6, step=1, width=80, help="Min offensive players (QB/RB/WR/TE) from this game"),
                "Max Off": st.column_config.NumberColumn("Max Off", min_value=0, max_value=9, step=1, width=80, help="Max offensive players from this game (0 = fade game)"),
                "Max RB": st.column_config.NumberColumn("Max RB", min_value=0, max_value=3, step=1, width=80, help="Max RBs from this game (1 = never roster opposing RBs together)"),
            },
            disabled=["Game"],
            hide_index=True,
            use_container_width=True,
            height=min(320, 42 + 35 * len(visible_game_df)),
            key="game_rules_editor",
            on_change=sync_game_rules,
            args=(visible_game_df['Game'].tolist(),)
        )

    # ==========================================================================
    # TAB 3: GAME-SCOPED CONDITIONAL RULE BUILDER
    # ==========================================================================
    with tab_cond:
        st.caption("Scope dropdowns to a single matchup to build surgical FantasyCruncher-style rules (e.g., *At most 1 of Chase, Higgins UNLESS Burrow*).")

        rc1, rc2 = st.columns([1.4, 2.6])
        with rc1:
            cond_game = st.selectbox("Scope to Matchup", ["All Games"] + ordered_games, key="cond_game_scope")
        with rc2:
            cond_type = st.selectbox("Rule Type", COND_RULE_TYPES, key="cond_rule_type")

        if cond_game == "All Games":
            scoped_df = df_all[df_all['Exclude'] == False]
        else:
            scoped_teams = matchups.get(cond_game, [])
            scoped_df = df_all[(df_all['Team'].isin(scoped_teams)) & (df_all['Exclude'] == False)]

        scoped_df = scoped_df.sort_values(['Team', 'Projection'], ascending=[True, False])
        scoped_ids = scoped_df['ID'].tolist()

        needs_triggers = cond_type in COND_RULE_TYPES[:3]
        trigger_label = "Exception Player(s) [UNLESS]" if cond_type == COND_RULE_TYPES[2] else "Trigger Player(s) [IF ANY]"

        if needs_triggers:
            p_col1, p_col2, p_col3 = st.columns([2.0, 2.0, 0.8])
            with p_col1:
                sel_triggers = st.multiselect(trigger_label, options=scoped_ids, format_func=lambda x: player_options[x], key="cond_triggers")
            with p_col2:
                sel_targets = st.multiselect("Target Player(s)", options=scoped_ids, format_func=lambda x: player_options[x], key="cond_targets")
            with p_col3:
                default_n = 0 if cond_type == COND_RULE_TYPES[1] else 1
                sel_n = st.number_input("N", min_value=0, max_value=6, value=default_n, step=1, key="cond_n")
        else:
            sel_triggers = []
            p_col1, p_col2 = st.columns([3.8, 1.0])
            with p_col1:
                sel_targets = st.multiselect("Target Player(s)", options=scoped_ids, format_func=lambda x: player_options[x], key="cond_targets")
            with p_col2:
                sel_n = st.number_input("N", min_value=0, max_value=6, value=1, step=1, key="cond_n")

        if st.button("➕ Add Custom Rule", use_container_width=True, key="add_cond_rule_btn"):
            if not sel_targets:
                st.error("Select at least one Target player.")
            elif needs_triggers and not sel_triggers:
                st.error(f"Select at least one player for {trigger_label}.")
            elif set(sel_triggers) & set(sel_targets):
                st.error("A player cannot be in both Triggers/Exceptions and Targets for the same rule.")
            else:
                st.session_state.conditional_rules.append({
                    'game': cond_game,
                    'type': cond_type,
                    'triggers': sel_triggers,
                    'targets': sel_targets,
                    'n': int(sel_n),
                })
                st.rerun()

        if st.session_state.conditional_rules:
            st.markdown("---")
            ah1, ah2 = st.columns([4, 1])
            ah1.markdown(f"**Active Custom Rules ({len(st.session_state.conditional_rules)})**")
            if ah2.button("Clear All", key="clear_all_cond_rules", use_container_width=True):
                st.session_state.conditional_rules = []
                st.rerun()

            for idx, r in enumerate(st.session_state.conditional_rules):
                trig_txt = ", ".join([player_short_name.get(pid, pid) for pid in r['triggers']])
                targ_txt = ", ".join([player_short_name.get(pid, pid) for pid in r['targets']])
                if r['type'] == COND_RULE_TYPES[0]:
                    desc = f"**[{r['game']}]** IF ANY ({trig_txt}) → **AT LEAST {r['n']}** of ({targ_txt})"
                elif r['type'] == COND_RULE_TYPES[1]:
                    desc = f"**[{r['game']}]** IF ANY ({trig_txt}) → **AT MOST {r['n']}** of ({targ_txt})"
                elif r['type'] == COND_RULE_TYPES[2]:
                    desc = f"**[{r['game']}]** **AT MOST {r['n']}** of ({targ_txt}) UNLESS ({trig_txt})"
                elif r['type'] == COND_RULE_TYPES[3]:
                    desc = f"**[{r['game']}]** **AT MOST {r['n']}** of ({targ_txt})"
                else:
                    desc = f"**[{r['game']}]** **AT LEAST {r['n']}** of ({targ_txt})"

                rc_text, rc_del = st.columns([6, 0.7])
                rc_text.markdown(desc)
                if rc_del.button("❌", key=f"del_cond_{idx}"):
                    st.session_state.conditional_rules.pop(idx)
                    st.rerun()

    # ==========================================================================
    # ACTION BAR (RESET & RUN)
    # ==========================================================================
    st.markdown("")
    b1, b2 = st.columns([1, 3])
    if b1.button("↺ Reset Pool Edits", use_container_width=True):
        st.session_state.player_data['Lock'] = False
        st.session_state.player_data['Exclude'] = False
        st.session_state.player_data['Min Exposure (%)'] = 0
        st.session_state.player_data['Max Exposure (%)'] = 100
        reset_all_projections(st.session_state.player_data)
        st.rerun()

    run_clicked = b2.button("🚀 Run Optimizer", type="primary", use_container_width=True)

    if run_clicked or st.session_state.pop("trigger_opt_rerun", False):
        st.session_state.exposure_counts = {pid: 0 for pid in st.session_state.player_data['ID'].tolist()}
        st.session_state.group_counts = {grp['name']: 0 for grp in st.session_state.custom_groups}

        with st.spinner("Optimizing..."):
            st.session_state.results_df = run_optimization(
                st.session_state.player_data, num_lineups, min_salary, randomness, correlation_pct,
                global_max_pct, min_low_own_players, low_own_threshold, own_col, min_unique,
                exposure_settings, avoid_dst_vs_offense, st.session_state.exclusion_rules,
                flex_settings, opt_metric, st.session_state.custom_groups,
                effective_game_rules, effective_team_rules,
                cap_unstacked_sal, max_unstacked_pair_sal, primary_sal_floor,
                st.session_state.conditional_rules
            )
            st.session_state.last_opt_metric = opt_metric

    # ==========================================================================
    # 5. PERSISTENT OUTPUT DASHBOARD & INLINE-EDITABLE EXPOSURE REPORT
    # ==========================================================================
    if st.session_state.results_df is not None and not st.session_state.results_df.empty:
        results_df = st.session_state.results_df
        used_metric = st.session_state.last_opt_metric

        st.divider()
        h1, h2 = st.columns([3, 1])
        h1.success(f"Generated {len(results_df)} Lineups optimized for {used_metric}!")
        all_dk_rows = pd.concat(results_df['DK_Upload_Row'].tolist(), ignore_index=True)
        h2.markdown(download_csv(all_dk_rows), unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Lineups", len(results_df))
        col2.metric("Avg Salary Spent", f"${results_df['Salary'].mean():.0f}")
        col3.metric(f"Avg Lineup {used_metric}", f"{results_df['Total Points'].mean():.2f}")

        if st.session_state.custom_groups:
            st.subheader("🧩 Custom Group & Stack Exposures")
            grp_summary_data = []
            for grp in st.session_state.custom_groups:
                count = st.session_state.group_counts.get(grp['name'], 0)
                pct = (count / len(results_df)) * 100
                p_labels = ", ".join([player_short_name.get(pid, pid) for pid in grp['player_ids']])
                grp_summary_data.append({
                    'Group': grp['name'],
                    'Players': p_labels,
                    'Target': f"{grp['min_pct']}%–{grp['max_pct']}%",
                    'Lineups': count,
                    'Exposure (%)': pct
                })
            st.dataframe(
                pd.DataFrame(grp_summary_data),
                column_config={
                    "Exposure (%)": st.column_config.ProgressColumn("Actual %", format="%.1f%%", min_value=0, max_value=100),
                },
                hide_index=True, use_container_width=True
            )

        st.subheader("📊 Player Exposure Report")
        show_zero_exp = st.checkbox(
            "Show 0% exposed players",
            value=False,
            key="exp_show_zero",
            help="Include non-excluded players with 0 lineups so you can boost their projection or set a Min% and re-run"
        )

        exp_data = []
        for _, r in st.session_state.player_data.iterrows():
            pid = r['ID']
            count = st.session_state.exposure_counts.get(pid, 0)
            if count > 0 or (show_zero_exp and not r['Exclude']):
                exp_pct = (count / len(results_df)) * 100
                own_val = float(r[own_col]) if own_col in r else 0.0
                exp_data.append({
                    'ID': pid,
                    'Player': r['Name'],
                    'Pos': r['Position'],
                    'Tm': r['Team'],
                    'Sal': r['Salary'],
                    'Proj': r['Projection'],
                    'Lineups': count,
                    'Exp %': exp_pct,
                    'Own %': own_val,
                    'Lev': exp_pct - own_val,
                    'Adj %': int(r['Boost (%)']),
                    'Min %': int(r['Min Exposure (%)']),
                    'Max %': int(r['Max Exposure (%)'])
                })

        if exp_data:
            exp_df = pd.DataFrame(exp_data).sort_values(['Lineups', 'Proj'], ascending=[False, False])

            ef1, ef2, ef3 = st.columns([2.2, 1.5, 1.3])
            with ef1:
                exp_pos = st.segmented_control(
                    "Exp Pos", ["All", "QB", "RB", "WR", "TE", "DST"],
                    default="All", selection_mode="single", label_visibility="collapsed", key="exp_pos_filter"
                )
            with ef2:
                exp_search = st.text_input("Exp Search", placeholder="🔍 Filter exposed players...", label_visibility="collapsed", key="exp_search")
            with ef3:
                exp_teams = sorted(exp_df['Tm'].dropna().unique().tolist())
                exp_team_filter = st.multiselect("Exp Team", exp_teams, placeholder="All Teams", label_visibility="collapsed", key="exp_team_filter")

            if exp_pos and exp_pos != "All":
                exp_df = exp_df[exp_df['Pos'] == exp_pos]
            if exp_search:
                exp_df = exp_df[exp_df['Player'].str.contains(exp_search, case=False, na=False)]
            if exp_team_filter:
                exp_df = exp_df[exp_df['Tm'].isin(exp_team_filter)]

            def sync_exposure_edits(visible_pids):
                edits = st.session_state.get("exp_editor", {}).get("edited_rows", {})
                for row_pos, changes in edits.items():
                    pid = visible_pids[int(row_pos)]
                    matches = st.session_state.player_data.index[st.session_state.player_data['ID'] == pid].tolist()
                    if not matches:
                        continue
                    orig_idx = matches[0]
                    if "Adj %" in changes:
                        val = changes["Adj %"]
                        apply_projection_boost(st.session_state.player_data, orig_idx, 0 if pd.isna(val) else val)
                    if "Min %" in changes and not pd.isna(changes["Min %"]):
                        st.session_state.player_data.at[orig_idx, 'Min Exposure (%)'] = changes["Min %"]
                    if "Max %" in changes and not pd.isna(changes["Max %"]):
                        st.session_state.player_data.at[orig_idx, 'Max Exposure (%)'] = changes["Max %"]

            exp_display_cols = ['Player', 'Pos', 'Tm', 'Sal', 'Lineups', 'Exp %', 'Own %', 'Lev', 'Adj %', 'Min %', 'Max %']

            st.data_editor(
                exp_df[exp_display_cols],
                column_config={
                    "Player": st.column_config.TextColumn("Player", width="medium"),
                    "Pos": st.column_config.TextColumn("Pos", width=45),
                    "Tm": st.column_config.TextColumn("Tm", width=50),
                    "Sal": st.column_config.NumberColumn("Sal", format="$%d", width=65),
                    "Lineups": st.column_config.NumberColumn("#", width=45),
                    "Exp %": st.column_config.ProgressColumn("Exp %", format="%.1f%%", min_value=0, max_value=100, width="small"),
                    "Own %": st.column_config.NumberColumn("Own%", format="%.1f%%", width=60),
                    "Lev": st.column_config.NumberColumn("Lev", format="%+.1f%%", width=60, help="Exposure % minus Ownership %"),
                    "Adj %": st.column_config.NumberColumn("Adj%", format="%+d%%", min_value=-90, max_value=200, step=5, width=60, help="Boost (+) or lower (-) projection % and re-run"),
                    "Min %": st.column_config.NumberColumn("Min%", format="%d%%", min_value=0, max_value=100, width=60, help="Edit to boost exposure and re-run"),
                    "Max %": st.column_config.NumberColumn("Max%", format="%d%%", min_value=0, max_value=100, width=60, help="Edit to cap exposure and re-run"),
                },
                disabled=['Player', 'Pos', 'Tm', 'Sal', 'Lineups', 'Exp %', 'Own %', 'Lev'],
                hide_index=True,
                use_container_width=True,
                key="exp_editor",
                on_change=sync_exposure_edits,
                args=(exp_df['ID'].tolist(),)
            )

            if st.button("🔄 Re-Run Optimizer with Updated Exposures / Projections", type="primary", use_container_width=True):
                st.session_state.trigger_opt_rerun = True
                st.rerun()

        st.divider()

        with st.expander(f"📋 View All {len(results_df)} Individual Lineups", expanded=False):
            for _, row in results_df.iterrows():
                cols = st.columns(3)
                cols[0].metric(f"Lineup {row['Lineup Num']}", f"{row['Total Points']:.2f} {used_metric}")
                cols[1].metric("Salary", f"${row['Salary']}")
                cols[2].metric("Rem. Salary", f"${SALARY_CAP - row['Salary']}")

                stack_summary = summarize_lineup_stack(row['Lineup_DF'])
                if stack_summary:
                    st.caption(stack_summary)

                display_metric = used_metric if used_metric in row['Lineup_DF'].columns else 'Projection'
                st.dataframe(
                    row['Lineup_DF'][['Position', 'Name', 'Team', 'Salary', display_metric]],
                    column_config={
                        "Position": st.column_config.Column("POS", width=55),
                        "Name": st.column_config.Column("PLAYER", width="medium"),
                        "Team": st.column_config.Column("TM", width=55),
                        "Salary": st.column_config.NumberColumn("SAL", format="$%d", width=70),
                        display_metric: st.column_config.NumberColumn(display_metric.upper(), format="%.2f", width=75),
                    },
                    hide_index=True, use_container_width=True
                )
                st.markdown("---")