import { useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { BookOpen, RotateCcw, Search, X } from 'lucide-react';
import PageContainer from '../components/layout/PageContainer';
import DiseaseCard from '../components/diseases/DiseaseCard';
import DiseaseDetailModal from '../components/diseases/DiseaseDetailModal';
import EmptyState from '../components/common/EmptyState';
import { DISEASE_CATALOG, SUPPORTED_SPECIES } from '../data/diseases';

export function DiseaseLibrary() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialSpecies = searchParams.get('species') || 'all';

  const [search, setSearch] = useState('');
  const [speciesFilter, setSpeciesFilter] = useState(
    SUPPORTED_SPECIES.includes(initialSpecies) ? initialSpecies : 'all'
  );
  const [conditionFilter, setConditionFilter] = useState('all');
  const [selectedItem, setSelectedItem] = useState(null);

  const filteredItems = useMemo(() => {
    const query = search.trim().toLowerCase();
    return DISEASE_CATALOG.filter((item) => {
      if (speciesFilter !== 'all' && item.plant !== speciesFilter) return false;
      if (conditionFilter === 'disease' && item.isHealthy) return false;
      if (conditionFilter === 'healthy' && !item.isHealthy) return false;

      if (!query) return true;
      const haystack = [
        item.plant,
        item.disease,
        item.category,
        item.summary,
        ...item.symptoms,
        ...item.prevention,
        ...item.treatment,
      ]
        .join(' ')
        .toLowerCase();
      return haystack.includes(query);
    });
  }, [search, speciesFilter, conditionFilter]);

  const hasFilters = Boolean(search || speciesFilter !== 'all' || conditionFilter !== 'all');

  const handleSpeciesChange = (value) => {
    setSpeciesFilter(value);
    if (value === 'all') {
      setSearchParams({});
    } else {
      setSearchParams({ species: value });
    }
  };

  const handleReset = () => {
    setSearch('');
    setSpeciesFilter('all');
    setConditionFilter('all');
    setSearchParams({});
  };

  return (
    <PageContainer
      title="Disease Library"
      subtitle={`Browse all ${DISEASE_CATALOG.length} supported classes across ${SUPPORTED_SPECIES.length} plant species, including symptoms, prevention practices, and extension-aligned management guidance.`}
    >
      <section className="card" style={{ marginBottom: 24 }} aria-label="Filter disease catalog">
        <div className="filters-bar">
          <div>
            <label
              htmlFor="catalog-search-input"
              style={{ display: 'block', fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}
            >
              Search diseases, crops, or symptoms
            </label>
            <div style={{ position: 'relative' }}>
              <Search
                size={15}
                aria-hidden="true"
                style={{
                  position: 'absolute',
                  left: 12,
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--text-muted)',
                  pointerEvents: 'none',
                }}
              />
              <input
                id="catalog-search-input"
                type="search"
                className="input"
                style={{ paddingLeft: 36, paddingRight: search ? 34 : 12 }}
                placeholder="e.g. Early Blight, Tomato, pustules, powdery…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {search ? (
                <button
                  type="button"
                  onClick={() => setSearch('')}
                  aria-label="Clear disease search"
                  style={{
                    position: 'absolute',
                    right: 10,
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--text-muted)',
                    padding: 4,
                    display: 'inline-flex',
                  }}
                >
                  <X size={14} aria-hidden="true" />
                </button>
              ) : null}
            </div>
          </div>

          <div>
            <label
              htmlFor="catalog-species-select"
              style={{ display: 'block', fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}
            >
              Plant species
            </label>
            <select
              id="catalog-species-select"
              className="select"
              value={speciesFilter}
              onChange={(e) => handleSpeciesChange(e.target.value)}
            >
              <option value="all">All species ({SUPPORTED_SPECIES.length})</option>
              {SUPPORTED_SPECIES.map((sp) => (
                <option key={sp} value={sp}>
                  {sp}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="catalog-condition-select"
              style={{ display: 'block', fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}
            >
              Condition type
            </label>
            <select
              id="catalog-condition-select"
              className="select"
              value={conditionFilter}
              onChange={(e) => setConditionFilter(e.target.value)}
            >
              <option value="all">All classes (38)</option>
              <option value="disease">Diseases only (26)</option>
              <option value="healthy">Healthy references (12)</option>
            </select>
          </div>

          <div>
            <button
              type="button"
              className="btn btn-secondary"
              style={{ width: '100%' }}
              disabled={!hasFilters}
              onClick={handleReset}
            >
              <RotateCcw size={14} aria-hidden="true" />
              Reset
            </button>
          </div>
        </div>
      </section>

      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
        <span className="tabular">
          {`Showing ${filteredItems.length} of ${DISEASE_CATALOG.length} supported classes`}
        </span>
      </div>

      {filteredItems.length === 0 ? (
        <EmptyState
          icon={BookOpen}
          title="No matching plant conditions found"
          description="Try broadening your search keywords or clearing the plant species and condition filters."
          action={
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleReset}>
              Clear All Filters
            </button>
          }
        />
      ) : (
        <div className="three-col-grid">
          {filteredItems.map((item) => (
            <DiseaseCard key={item.id} item={item} onSelect={setSelectedItem} />
          ))}
        </div>
      )}

      <DiseaseDetailModal item={selectedItem} onClose={() => setSelectedItem(null)} />
    </PageContainer>
  );
}

export default DiseaseLibrary;
