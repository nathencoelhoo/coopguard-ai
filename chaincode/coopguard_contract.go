// Reference Fabric chaincode (not deployed or audited). Deploy with the default policy:
// OutOf(2,'CooperativeMSP.peer','DirectorateMSP.peer','InsurerMSP.peer')
// Tier 2 payout keys require all three orgs through state-based endorsement.
// UPI payment is made off-chain by a service that listens for the emitted events.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/hyperledger/fabric-chaincode-go/pkg/statebased"
	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

type Reading struct {
	Unix int64   `json:"unix"`
	Risk float64 `json:"risk"`
	DO   float64 `json:"do"`
}

type Contract struct{ contractapi.Contract }

// RegisterPond locks the pond's payout key to 3-of-3 endorsement. One policy per crop cycle.
func (c *Contract) RegisterPond(ctx contractapi.TransactionContextInterface, pond string) error {
	key := "payout:" + pond
	if old, err := ctx.GetStub().GetState(key); err != nil || old != nil {
		return errors.New("already registered or unreadable")
	}
	ep, err := statebased.NewStateEP(nil)
	if err != nil {
		return err
	}
	if err = ep.AddOrgs(statebased.RoleTypePeer, "CooperativeMSP", "DirectorateMSP", "InsurerMSP"); err != nil {
		return err
	}
	policy, err := ep.Policy()
	if err != nil {
		return err
	}
	if err = ctx.GetStub().PutState(key, []byte("OPEN")); err != nil {
		return err
	}
	return ctx.GetStub().SetStateValidationParameter(key, policy)
}

// EvaluatePondRisk takes consecutive 15-minute readings, oldest first, and returns 0, 1 or 2.
func (c *Contract) EvaluatePondRisk(ctx contractapi.TransactionContextInterface, readingsJSON string) (int, error) {
	var r []Reading
	if err := json.Unmarshal([]byte(readingsJSON), &r); err != nil || len(r) < 2 {
		return 0, errors.New("need at least two readings")
	}
	for i := 1; i < len(r); i++ {
		if r[i].Unix-r[i-1].Unix != 900 {
			return 0, errors.New("readings must be 15 minutes apart")
		}
	}
	a, b := r[len(r)-2], r[len(r)-1]
	if b.Risk >= 0.80 && a.DO < 3.5 && b.DO < 3.5 {
		return 2, nil
	}
	if len(r) < 24 {
		return 0, nil
	}
	for _, x := range r[len(r)-24:] {
		if x.Risk < 0.65 || x.Risk >= 0.80 {
			return 0, nil
		}
	}
	return 1, nil
}

func (c *Contract) IssueTier1BiosecurityVoucher(ctx contractapi.TransactionContextInterface, pond, readings string, rupees int) error {
	tier, err := c.EvaluatePondRisk(ctx, readings)
	if err != nil || tier != 1 || rupees < 2500 || rupees > 5000 {
		return errors.New("Tier 1 conditions not met")
	}
	key := "voucher:" + pond
	if old, err := ctx.GetStub().GetState(key); err != nil || old != nil {
		return errors.New("already issued or unreadable")
	}
	val := []byte(fmt.Sprint(rupees))
	if err := ctx.GetStub().PutState(key, val); err != nil {
		return err
	}
	return ctx.GetStub().SetEvent("Tier1Voucher", []byte(pond+":"+string(val)))
}

// The amount comes from the insurer's policy terms; production code must store and read it on-chain.
func (c *Contract) ExecuteTier2ParametricPayout(ctx contractapi.TransactionContextInterface, pond, readings string) error {
	tier, err := c.EvaluatePondRisk(ctx, readings)
	if err != nil || tier != 2 {
		return errors.New("Tier 2 conditions not met")
	}
	key := "payout:" + pond
	if state, err := ctx.GetStub().GetState(key); err != nil || string(state) != "OPEN" {
		return errors.New("not registered or already paid")
	}
	if err := ctx.GetStub().PutState(key, []byte("TRIGGERED")); err != nil {
		return err
	}
	return ctx.GetStub().SetEvent("Tier2Payout", []byte(pond))
}

func (c *Contract) MintExportTraceabilityHash(ctx contractapi.TransactionContextInterface, pond, sensorLogHash, labCertID string) (string, error) {
	if sensorLogHash == "" || labCertID == "" {
		return "", errors.New("sensor log hash and lab residue certificate are required")
	}
	h := fmt.Sprintf("%x", sha256.Sum256([]byte(pond+"|"+sensorLogHash+"|"+labCertID)))
	return h, ctx.GetStub().PutState("passport:"+pond, []byte(h))
}

func main() {
	cc, err := contractapi.NewChaincode(&Contract{})
	if err != nil {
		panic(err)
	}
	if err := cc.Start(); err != nil {
		panic(err)
	}
}
